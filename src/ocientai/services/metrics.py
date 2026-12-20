"""Layer 3: semantic metric layer — named metrics, one canonical definition.

Seeded from the catalog during Run Glossary/All; stored in SQLite; matched
metrics are injected into the LLM prompt with a must-reuse instruction, and
the critic flags SQL that reinvents a metric differently.

Seeding is catalog-derived, in two layers:

1. Generic seeds for ANY schema: ``<table>_count`` per table and
   ``total_<column>`` / ``average_<column>`` per numeric (non-key) column,
   named only from words the catalog actually contains. A hospital DB gets
   ``patient_count`` / ``total_bed_days``; it never gets revenue.
2. Named templates from config/seeds.toml ``[[metrics]]`` (revenue,
   order_count, ...) applied ONLY when their trigger words are present in
   the catalog as whole name tokens (table_hint token + a column-hint
   column), so e.g. revenue seeds only on an orders-like table with an
   amount column — never from a substring like ``reorder_points``.
   The generated ``[[metric_patterns]]`` bank in seeds.toml is inert
   vocabulary and is deliberately NOT seeded.

Generic seeds whose expression duplicates a named template are skipped, so
the canonical named metric wins (revenue, not a second total_amount).
"""
import re

NUMERIC_TYPES = ("INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "DOUBLE",
                 "LONG", "NUMBER")
# Caps keep a huge catalog from flooding the metric layer / prompt matching.
MAX_NUMERIC_PER_TABLE = 6
MAX_METRICS = 80


def templates(tenant_id: str = "") -> list[tuple]:
    """Named metric templates from config/seeds.toml (hot-reloaded)."""
    from ocientai.services.rules_config import load_rules
    out = []
    for entry in load_rules("seeds", tenant_id).get("metrics", []) or []:
        out.append((entry["name"], tuple(entry.get("column_hints", [])),
                    entry.get("aggregate", "SUM"),
                    list(entry.get("synonyms", [])),
                    entry.get("filter_hint", ""),
                    entry.get("table_hint", "")))
    return out


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 3:
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    return word[:-1] if word.endswith("s") and len(word) > 1 else word


def _tokens(name: str) -> set[str]:
    """Whole name tokens, singularised: order_items -> {order, item}."""
    return {_singular(t) for t in re.split(r"[^a-z0-9]+", name.lower()) if t}


def _is_numeric(col) -> bool:
    if col.is_primary_key or col.name.lower().endswith("_id"):
        return False
    if any(t in (col.data_type or "").upper() for t in NUMERIC_TYPES):
        return True
    # Untyped column (some adapters): trust profiled numeric bounds only.
    return not (col.data_type or "").strip() and isinstance(
        getattr(col, "min_value", None), (int, float)) and not isinstance(
        getattr(col, "min_value", None), bool)


def _human(name: str) -> str:
    return name.replace("_", " ").strip()


def _filter_note(table, filt: str) -> str:
    """Definition suffix for a template filter, only when the catalog
    actually supports it (status column exists and, if profiled, the
    filtered value is among its distinct values)."""
    if not filt or not table.column("status"):
        return "."
    match = re.search(r"'([^']*)'", filt)
    values = table.column("status").distinct_values or []
    if match and values and match.group(1) not in [str(v) for v in values]:
        return "."
    return f" for {filt} rows only."


def _named_metrics(catalog, tenant_id: str, seen_names: set,
                   seen_exprs: set) -> list[dict]:
    metrics = []
    # Base tables before junction/line tables (orders before order_items),
    # so e.g. order_count counts orders, not order line items.
    for table in sorted(catalog.tables, key=lambda t: (len(t.name), t.name)):
        table_tokens = _tokens(table.name)
        for name, hints, agg, synonyms, filt, table_hint in templates(tenant_id):
            if name in seen_names:
                continue
            # Trigger words must be catalog words: whole-token table hint
            # (order matches orders/order_items, not reorder_points).
            if table_hint and _singular(table_hint.lower()) not in table_tokens:
                continue
            col = next((c for c in table.columns
                        if c.name.lower() in hints
                        and (agg == "COUNT" or _is_numeric(c)
                             or not (c.data_type or "").strip())), None)
            if not col:
                continue
            expr = f"{agg}({table.name}.{col.name})"
            metrics.append({
                "name": name, "expression": expr,
                "definition": f"Canonical {name}: {agg} of "
                              f"{table.name}.{col.name}"
                              + _filter_note(table, filt),
                "synonyms": synonyms, "table": table.name, "source": "auto"})
            seen_names.add(name)
            seen_exprs.add(expr)
    return metrics


def _generic_metrics(catalog, seen_names: set, seen_exprs: set) -> list[dict]:
    metrics = []
    base = len(seen_names)  # named templates already seeded

    def add(name, expr, definition, synonyms, table_name):
        if base + len(metrics) >= MAX_METRICS:
            return
        if name in seen_names or expr in seen_exprs:
            return
        metrics.append({"name": name, "expression": expr,
                        "definition": definition, "synonyms": synonyms,
                        "table": table_name, "source": "auto"})
        seen_names.add(name)
        seen_exprs.add(expr)

    for table in sorted(catalog.tables, key=lambda t: (len(t.name), t.name)):
        if not table.columns:
            continue
        singular = "_".join(_singular(t) for t in table.name.lower().split("_"))
        key = next((c for c in table.columns if c.is_primary_key),
                   table.columns[0])
        add(f"{singular}_count", f"COUNT({table.name}.{key.name})",
            f"Canonical {singular}_count: COUNT of {table.name}.{key.name}.",
            [f"number of {_human(table.name)}",
             f"count of {_human(table.name)}"], table.name)
        numeric = [c for c in table.columns if _is_numeric(c)]
        for col in numeric[:MAX_NUMERIC_PER_TABLE]:
            col_base = re.sub(r"^(total|average|avg|sum)_", "", col.name.lower())
            for prefix, agg in (("total", "SUM"), ("average", "AVG")):
                expr = f"{agg}({table.name}.{col.name})"
                name = f"{prefix}_{col_base}"
                if name in seen_names and expr not in seen_exprs:
                    # Same column name on another table: qualify by table.
                    name = f"{singular}_{prefix}_{col_base}"
                add(name, expr,
                    f"Canonical {name}: {agg} of {table.name}.{col.name}.",
                    [f"{prefix} {_human(col.name)}",
                     f"{agg.lower()} of {_human(col.name)}"], table.name)
    return metrics


def seed_metrics(catalog, tenant_id: str = "") -> list[dict]:
    """Catalog-derived metric seeds: gated named templates first (canonical
    names win), then generic per-table/per-numeric-column seeds."""
    if catalog is None or not getattr(catalog, "tables", None):
        return []
    seen_names: set = set()
    seen_exprs: set = set()
    return (_named_metrics(catalog, tenant_id, seen_names, seen_exprs)
            + _generic_metrics(catalog, seen_names, seen_exprs))


def match_metrics(question: str, metrics: list[dict]) -> list[dict]:
    q = question.lower()
    hits = []
    for m in metrics:
        terms = [m["name"].replace("_", " ")] + list(m.get("synonyms") or [])
        if any(re.search(rf"\b{re.escape(t)}\b", q) for t in terms if t):
            hits.append(m)
    return hits


def metric_prompt(metrics: list[dict]) -> str:
    if not metrics:
        return ""
    lines = ["SEMANTIC METRICS (must reuse these exact expressions; never reinvent):"]
    lines += [f"METRIC {m['name']} = {m['expression']}  -- {m['definition']}"
              for m in metrics]
    return "\n".join(lines)
