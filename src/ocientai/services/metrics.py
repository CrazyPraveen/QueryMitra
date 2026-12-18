"""Layer 3: semantic metric layer — named metrics, one canonical definition.

Seeded from the catalog during Run Glossary/All; stored in SQLite; matched
metrics are injected into the LLM prompt with a must-reuse instruction, and
the critic flags SQL that reinvents a metric differently.
"""
import re

# metric name -> (column-name hints, aggregate, synonyms, filter hint)
TEMPLATES = [
    ("revenue", ("total_amount", "amount", "revenue"), "SUM",
     ["sales", "income", "earnings", "varumanam", "வருமானம்"], "status = 'completed'"),
    ("order_count", ("order_id", "id"), "COUNT", ["orders", "purchases"], ""),
    ("average_order_value", ("total_amount", "amount"), "AVG",
     ["aov", "avg order", "average order"], ""),
    ("customer_count", ("customer_id", "id"), "COUNT",
     ["customers", "users", "clients", "vaadikkaiyaalar"], ""),
]


def seed_metrics(catalog) -> list[dict]:
    metrics, seen = [], set()
    # Base tables before junction/line tables (orders before order_items),
    # so e.g. order_count counts orders, not order line items.
    for table in sorted(catalog.tables, key=lambda t: (len(t.name), t.name)):
        for name, hints, agg, synonyms, filt in TEMPLATES:
            if name in seen:
                continue
            col = next((c for c in table.columns
                        if c.name.lower() in hints
                        and (agg == "COUNT" or any(t in (c.data_type or "").upper()
                             for t in ("INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "")))), None)
            if not col:
                continue
            # revenue/aov belong on an orders-like table; counts match by name
            if name in ("revenue", "average_order_value") and "order" not in table.name:
                continue
            if name == "customer_count" and "customer" not in table.name:
                continue
            if name == "order_count" and "order" not in table.name:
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
