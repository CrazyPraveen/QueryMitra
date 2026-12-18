"""Run Metadata / Run Profiling / Run Glossary / Run All pipelines."""
import re

from querymitra.config import AppConfig
from querymitra.domain.catalog import Catalog, GlossaryTerm, Join

PII_PATTERNS = {
    "email": re.compile(r"e[-_]?mail", re.I),
    "phone": re.compile(r"phone|mobile|contact_no", re.I),
    "name": re.compile(r"(^|_)(full_?name|first_?name|last_?name|customer_name|person)", re.I),
    "address": re.compile(r"address|street|pincode|zip", re.I),
    "government_id": re.compile(r"aadhaar|pan_no|ssn|passport", re.I),
    "payment": re.compile(r"card_no|account_no|iban|upi", re.I),
}
SYNONYMS = {
    "customer": ["client", "buyer", "user"], "order": ["purchase", "transaction", "sale"],
    "amount": ["value", "revenue", "total"], "city": ["location", "place"],
    "status": ["state"], "quantity": ["qty", "units"], "price": ["cost", "rate"],
    "date": ["day"], "ts": ["timestamp", "time", "when"], "id": ["identifier", "code"],
}


def run_metadata(adapter, store) -> Catalog:
    catalog = adapter.fetch_catalog()
    # preserve profiling from a previous run for unchanged columns
    old = store.load_catalog()
    if old:
        for table in catalog.tables:
            old_table = old.table(table.name)
            if old_table:
                table.row_count = old_table.row_count
                for col in table.columns:
                    oc = old_table.column(col.name)
                    if oc and oc.distinct_count is not None:
                        col.distinct_count, col.distinct_values = oc.distinct_count, oc.distinct_values
                        col.null_pct, col.min_value, col.max_value = oc.null_pct, oc.min_value, oc.max_value
                        col.sample_values, col.pii_tag = oc.sample_values, oc.pii_tag
        catalog.joins = catalog.joins or old.joins
    store.save_catalog(catalog)
    store.log_run("metadata", "ok", f"{len(catalog.tables)} tables")
    return catalog


def _pii_tag(column_name: str) -> str:
    for tag, pattern in PII_PATTERNS.items():
        if pattern.search(column_name):
            return tag
    return ""


def _infer_joins(catalog: Catalog) -> list[Join]:
    joins = list(catalog.joins)
    known = {(j.left_table, j.left_column) for j in joins}
    pk_tables = {}
    for table in catalog.tables:
        for col in table.columns:
            if col.is_primary_key:
                pk_tables[col.name.lower()] = table.name
    for table in catalog.tables:
        for col in table.columns:
            target = pk_tables.get(col.name.lower())
            if target and target != table.name and (table.name, col.name) not in known:
                joins.append(Join(table.name, col.name, target, col.name, source="inferred"))
    return joins


def run_profiling(adapter, store, config: AppConfig) -> Catalog:
    catalog = store.load_catalog() or run_metadata(adapter, store)
    for table in catalog.tables:
        if table.kind not in ("table", "collection"):
            continue
        profile = adapter.profile_table(table.name, config.sample_rows,
                                        columns=[c.name for c in table.columns])
        table.row_count = profile["row_count"]
        for col in table.columns:
            stats = profile["columns"].get(col.name)
            if not stats:
                continue
            col.distinct_count = stats["distinct_count"]
            col.null_pct = stats["null_pct"]
            col.min_value, col.max_value = stats["min_value"], stats["max_value"]
            col.pii_tag = _pii_tag(col.name)
            keep_values = (stats["distinct_count"] is not None
                           and stats["distinct_count"] <= config.distinct_value_cap
                           and (config.store_pii_values or not col.pii_tag))
            col.distinct_values = stats["distinct_values"][:config.distinct_value_cap] if keep_values else []
            col.sample_values = [] if col.pii_tag and not config.store_pii_values else stats["sample_values"]
    catalog.joins = _infer_joins(catalog)
    store.save_catalog(catalog)
    store.log_run("profiling", "ok", f"{len(catalog.joins)} joins")
    return catalog


def _humanise(name: str) -> str:
    return name.replace("_", " ").strip()


def generate_glossary(catalog: Catalog) -> list[GlossaryTerm]:
    terms: list[GlossaryTerm] = []
    for table in catalog.tables:
        singular = table.name[:-1] if table.name.endswith("s") else table.name
        terms.append(GlossaryTerm(
            term=_humanise(singular), kind="entity", maps_to=table.qualified,
            definition=f"Records in the {table.name} table"
                       + (f" ({table.row_count} rows)" if table.row_count else "") + ".",
            synonyms=SYNONYMS.get(singular, [])))
        for col in table.columns:
            words = col.name.split("_")
            synonyms = sorted({s for w in words for s in SYNONYMS.get(w, [])})
            definition = f"{_humanise(col.name)} of a {_humanise(singular)} ({col.data_type or 'value'})"
            if col.distinct_values:
                definition += f"; values include {', '.join(map(str, col.distinct_values[:6]))}"
            terms.append(GlossaryTerm(term=_humanise(col.name), definition=definition + ".",
                                      synonyms=synonyms, maps_to=f"{table.name}.{col.name}"))
            if any(w in col.name for w in ("amount", "price", "revenue", "total")) and \
                    any(t in col.data_type.upper() for t in ("INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "DOUBLE", "LONG", "")):
                terms.append(GlossaryTerm(
                    term=f"total {_humanise(col.name)}", kind="metric",
                    definition=f"Sum of {col.name} across {table.name}.",
                    synonyms=["revenue", "sales"] if "amount" in col.name else [],
                    maps_to=f"SUM({table.name}.{col.name})"))
    # de-duplicate by term, keep first
    seen, unique = set(), []
    for term in terms:
        if term.term.lower() not in seen:
            seen.add(term.term.lower())
            unique.append(term)
    return unique


def run_glossary(store, catalog: Catalog | None = None) -> list[GlossaryTerm]:
    catalog = catalog or store.load_catalog()
    if catalog is None:
        raise RuntimeError("run metadata first")
    terms = generate_glossary(catalog)
    store.save_glossary(terms)
    from querymitra.services.metrics import seed_metrics
    store.save_metrics(seed_metrics(catalog))
    store.log_run("glossary", "ok", f"{len(terms)} terms")
    return store.load_glossary()


SEED_EXAMPLES = [
    ("how many customers are there?", "SELECT COUNT(*) AS total_customers FROM customers"),
    ("total revenue by city", "SELECT c.city, SUM(o.total_amount) AS revenue FROM orders o "
     "JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.city ORDER BY revenue DESC"),
    ("orders by status", "SELECT status, COUNT(*) AS orders FROM orders GROUP BY status"),
]


def run_all(adapter, store, config: AppConfig) -> dict:
    catalog = run_metadata(adapter, store)
    catalog = run_profiling(adapter, store, config)
    glossary = run_glossary(store, catalog)
    existing = {t.name for t in catalog.tables}
    for question, sql in SEED_EXAMPLES:
        if all(name in existing for name in re.findall(r"FROM (\w+)|JOIN (\w+)", sql) for name in name if name):
            store.add_example(question, sql, source="seed")
    store.log_run("all", "ok")
    return {"tables": len(catalog.tables), "joins": len(catalog.joins),
            "glossary_terms": len(glossary), "examples": len(store.examples()),
            "metrics": len(store.load_metrics())}
