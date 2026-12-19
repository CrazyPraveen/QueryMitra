"""Layer 3: semantic metric layer — named metrics, one canonical definition.

Seeded from the catalog during Run Glossary/All; stored in SQLite; matched
metrics are injected into the LLM prompt with a must-reuse instruction, and
the critic flags SQL that reinvents a metric differently.
"""
import re

def templates(tenant_id: str = "") -> list[tuple]:
    """Metric seed templates from config/seeds.toml (hot-reloaded)."""
    from ocientai.services.rules_config import load_rules
    out = []
    for entry in load_rules("seeds", tenant_id).get("metrics", []) or []:
        out.append((entry["name"], tuple(entry.get("column_hints", [])),
                    entry.get("aggregate", "SUM"),
                    list(entry.get("synonyms", [])),
                    entry.get("filter_hint", ""),
                    entry.get("table_hint", "")))
    return out


def seed_metrics(catalog, tenant_id: str = "") -> list[dict]:
    metrics, seen = [], set()
    # Base tables before junction/line tables (orders before order_items),
    # so e.g. order_count counts orders, not order line items.
    for table in sorted(catalog.tables, key=lambda t: (len(t.name), t.name)):
        for name, hints, agg, synonyms, filt, table_hint in templates(tenant_id):
            if name in seen:
                continue
            col = next((c for c in table.columns
                        if c.name.lower() in hints
                        and (agg == "COUNT" or any(t in (c.data_type or "").upper()
                             for t in ("INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "")))), None)
            if not col:
                continue
            # revenue/aov belong on an orders-like table; counts match by name
            if table_hint and table_hint not in table.name:
                continue
            expr = f"{agg}({table.name}.{col.name})"
            if filt and table.column("status"):
                expr += f" FILTER (WHERE {table.name}.{filt})" \
                    if False else ""  # portable: filter noted in definition
            metrics.append({
                "name": name, "expression": f"{agg}({table.name}.{col.name})",
                "definition": f"Canonical {name}: {agg} of {table.name}.{col.name}"
                              + (f" for {filt} rows only." if filt and table.column("status") else "."),
                "synonyms": synonyms, "table": table.name, "source": "auto"})
            seen.add(name)
    return metrics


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
