"""Dynamic suggestion chips: generated from the connected catalog,
glossary, metrics and few-shot examples — never hardcoded table names.

Priority: approved/history/seed few-shot questions (diverse across
tables) -> metric questions (capped, so a large generic metric layer
cannot crowd out the catalog) -> catalog-derived questions (counts,
group-by a low-cardinality dimension, total measure by dimension)
-> generic fallback when nothing is connected yet. Every question is
built from catalog/glossary/metric names; no domain words are added.
"""
from collections import Counter

from ocientai.services.tuning import tune, tune_list

GENERIC = tune_list("suggestions", "generic_questions",
                    ["What tables are available?",
                     "How many rows are in the largest table?",
                     "Show me the columns of the first table"])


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
    added = 0
    for m in metrics:
        if len(out) >= limit or added >= tune("suggestions", "metric_cap", 3):
            break
        before = len(out)
        add(f"What is {_human(m.get('name', ''))}?", "metric")
        added += len(out) - before


def _add_catalog(store, add, out, limit):
    catalog = None
    try:
        catalog = store.load_catalog()
    except Exception:
        catalog = None
    if catalog and catalog.tables and len(out) < limit:
        tables = sorted(catalog.tables,
                        key=lambda t: -(t.row_count or 0))
        for t in tables[:tune("suggestions", "catalog_tables", 3)]:
            add(f"How many rows in {_human(t.name)}?", "catalog")
        for t in tables:
            if len(out) >= limit:
                break
            dims = [c for c in t.columns
                    if not c.is_primary_key and not c.pii_tag
                    and not c.name.lower().endswith(("_id", "_ts", "_date"))
                    and not any(k in (c.data_type or "").upper() for k in
                                ("INT", "REAL", "DECIMAL", "FLOAT",
                                 "NUMERIC", "DATE", "TIME"))
                    and c.distinct_count is not None
                    and tune("suggestions", "dimension_min_distinct", 2) <= c.distinct_count <= tune("suggestions", "dimension_max_distinct", 50)]
            if dims:
                add(f"Count of {_human(t.name)} by "
                    f"{_human(dims[0].name)}", "catalog")
                measures = [c for c in t.columns
                            if not c.is_primary_key
                            and not c.name.lower().endswith("_id")
                            and any(k in (c.data_type or "").upper()
                                    for k in ("INT", "REAL", "DECIMAL",
                                              "FLOAT", "NUMERIC"))]
                if measures and len(out) < limit:
                    add(f"Total {_human(measures[0].name)} by "
                        f"{_human(dims[0].name)} in {_human(t.name)}",
                        "catalog")
        try:
            terms = store.load_glossary()
        except Exception:
            terms = []
        glossary_added = 0
        for term in terms:
            if len(out) >= limit or glossary_added >= tune("suggestions", "glossary_cap", 2):
                break
            if getattr(term, "kind", "") == "metric":
                before = len(out)
                add(f"What is {_human(term.term)}?", "glossary")
                glossary_added += len(out) - before
    return catalog


def build_suggestions(store, limit: int | None = None) -> dict:
    limit = max(1, min(int(limit or tune("suggestions", "default_limit", 8)),
                       tune("suggestions", "max_limit", 24)))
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
