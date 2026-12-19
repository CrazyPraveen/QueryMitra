"""Dynamic suggestion chips: generated from the connected catalog,
glossary, metrics and few-shot examples — never hardcoded table names.

Priority: approved/history/seed few-shot questions (diverse across
tables) -> metric questions -> catalog-derived questions (counts,
group-by a low-cardinality dimension, top values) -> generic fallback
when nothing is connected yet.
"""
from collections import Counter

GENERIC = ["What tables are available?",
           "How many rows are in the largest table?",
           "Show me the columns of the first table"]


def _human(name: str) -> str:
    return str(name).replace("_", " ").strip()


def _add_few_shot(store, add, out, limit):
    examples = []
    try:
        examples = store.examples()
    except Exception:
        examples = []
    # few-shot first, round-robin across tables for diversity;
    # human-approved/history before auto seeds within a table
    rank = {"approved": 0, "history": 1, "feedback": 1, "seed_table": 2}
    by_table: dict[str, list[dict]] = {}
    for e in sorted(examples, key=lambda e: rank.get(e.get("source", ""), 3)):
        by_table.setdefault(e.get("table") or "", []).append(e)
    while by_table and len(out) < limit:
        for table in list(by_table):
            if by_table[table]:
                e = by_table[table].pop(0)
                add(e["question"], f"few_shot:{e.get('source') or 'example'}")
            if not by_table[table]:
                del by_table[table]
    return examples


def _add_metrics(store, add, out, limit):
    try:
        metrics = store.load_metrics()
    except Exception:
        metrics = []
    for m in metrics:
        if len(out) >= limit:
            break
        add(f"What is {_human(m.get('name', ''))}?", "metric")


def _add_catalog(store, add, out, limit):
    catalog = None
    try:
        catalog = store.load_catalog()
    except Exception:
        catalog = None
    if catalog and catalog.tables and len(out) < limit:
        tables = sorted(catalog.tables,
                        key=lambda t: -(t.row_count or 0))
        for t in tables[:3]:
            add(f"How many rows in {_human(t.name)}?", "catalog")
        for t in tables:
            if len(out) >= limit:
                break
            dims = [c for c in t.columns
                    if not c.is_primary_key and not c.pii_tag
                    and c.distinct_count is not None
                    and 2 <= c.distinct_count <= 50]
            if dims:
                add(f"Count of {_human(t.name)} by "
                    f"{_human(dims[0].name)}", "catalog")
        try:
            terms = store.load_glossary()
        except Exception:
            terms = []
        for term in terms:
            if len(out) >= limit:
                break
            if getattr(term, "kind", "") == "metric":
                add(f"What is {_human(term.term)}?", "glossary")
    return catalog


def build_suggestions(store, limit: int = 8) -> dict:
    limit = max(1, min(int(limit or 8), 24))
    out: list[dict] = []
    seen: set[str] = set()

    def add(question: str, source: str) -> None:
        q = " ".join(str(question or "").split()).strip()
        if q and q.lower() not in seen and len(out) < limit:
            seen.add(q.lower())
            out.append({"question": q, "source": source})

    examples = _add_few_shot(store, add, out, limit)
    _add_metrics(store, add, out, limit)
    catalog = _add_catalog(store, add, out, limit)

    if not out:
        for q in GENERIC:
            add(q, "generic")
    return {"suggestions": out,
            "sources": dict(Counter(s["source"].split(":")[0]
                                     for s in out)),
            "catalog_tables": len(catalog.tables) if catalog else 0,
            "few_shot_examples": len(examples)}
