"""Run Metadata / Run Profiling / Run Glossary / Run All pipelines.

v1.4 scale: profiling runs tables in parallel (thread pool), skips
unchanged tables incrementally (fingerprint = row count + MAX(TimeKey)
+ schema hash), and samples partition-aware (newest TimeKey first).
All aggregate stats are pushed down to the database — rows never leave it.
"""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

from ocientai.config import AppConfig
from ocientai.domain.catalog import Catalog, GlossaryTerm, Join
from ocientai.core.logging_setup import get_logger
log = get_logger('pipeline')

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
                        col.distinct_approx = oc.distinct_approx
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


def _apply_profile(table, profile: dict, config: AppConfig, only_columns=None) -> None:
    """Apply profiling stats to a table (or only named columns)."""
    if only_columns is None:
        table.row_count = profile["row_count"]
        table.profile_sampled = bool(profile.get("sampled"))
        table.profile_sample_size = profile.get("sample_size")
    for col in table.columns:
        if only_columns is not None and col.name not in only_columns:
            continue
        stats = profile["columns"].get(col.name)
        if not stats:
            continue
        col.distinct_count = stats["distinct_count"]
        col.distinct_approx = bool(stats.get("distinct_approx"))
        col.null_pct = stats["null_pct"]
        col.min_value, col.max_value = stats["min_value"], stats["max_value"]
        col.pii_tag = _pii_tag(col.name)
        keep_values = (stats["distinct_count"] is not None
                       and stats["distinct_count"] <= config.distinct_value_cap
                       and (config.store_pii_values or not col.pii_tag))
        col.distinct_values = stats["distinct_values"][:config.distinct_value_cap] if keep_values else []
        col.sample_values = [] if col.pii_tag and not config.store_pii_values else stats["sample_values"]


def sampling_strategy(row_count, sample_rows: int) -> dict:
    """Per-size strategy: exact for small, capped sample for large,
    sqrt-scaled sample for huge (stats quality grows with sqrt(n))."""
    if not row_count or row_count <= sample_rows:
        return {"mode": "exact", "sample_size": row_count or 0}
    if row_count <= sample_rows * 100:
        return {"mode": "sample", "sample_size": sample_rows}
    return {"mode": "huge_sample",
            "sample_size": min(sample_rows, max(10000, int(row_count ** 0.5) * 10))}


def _partition_column(table) -> str:
    if table.time_key:
        return table.time_key
    for col in table.columns:  # date/ts column = natural partition key
        if any(h in col.name.lower() for h in ("_ts", "_date", "created", "event_time")):
            return col.name
    return ""


def _profile_one(adapter, table, config: AppConfig, columns=None) -> None:
    strategy = sampling_strategy(table.row_count, config.sample_rows)
    sample = strategy["sample_size"] or config.sample_rows
    kwargs = {"columns": columns or [c.name for c in table.columns]}
    try:
        profile = adapter.profile_table(
            table.name, sample, partition_column=_partition_column(table), **kwargs)
    except TypeError:  # adapters without partition support (e.g. Mongo)
        profile = adapter.profile_table(table.name, sample, **kwargs)
    _apply_profile(table, profile, config, only_columns=set(columns) if columns else None)


def _fingerprint(adapter, table) -> str | None:
    fn = getattr(adapter, "table_fingerprint", None)
    if fn is None:
        return None
    try:
        signal = fn(table.name, _partition_column(table))
    except Exception as exc:
        log.warning("fingerprint failed for %s: %s", table.name, exc)
        return None
    schema = ",".join(f"{c.name}:{c.data_type}" for c in table.columns)
    raw = json.dumps(signal, default=str, sort_keys=True) + "|" + schema
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def run_profiling(adapter, store, config: AppConfig) -> Catalog:
    catalog = store.load_catalog() or run_metadata(adapter, store)
    tables = [t for t in catalog.tables if t.kind in ("table", "collection")]
    incremental = bool(config.perf_flag("incremental_profiling", True))
    stored = {}
    if incremental:
        try:
            stored = json.loads(store.get_preference("profile_fingerprints", "{}"))
        except (TypeError, ValueError):
            stored = {}
    todo, skipped, fingerprints = [], [], {}
    for table in tables:
        already = table.row_count is not None and any(
            c.distinct_count is not None for c in table.columns)
        fingerprint = _fingerprint(adapter, table) if incremental else None
        if fingerprint:
            fingerprints[table.name] = fingerprint
        if incremental and already and fingerprint \
                and stored.get(table.name) == fingerprint:
            skipped.append(table.name)  # unchanged: keep existing profile
        else:
            todo.append(table)
    workers = max(1, int(config.perf_flag("profile_workers", 4)))
    if workers > 1 and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="profile") as pool:
            list(pool.map(lambda t: _profile_one(adapter, t, config), todo))
    else:
        for table in todo:
            _profile_one(adapter, table, config)
    if fingerprints:
        store.set_preference("profile_fingerprints",
                             json.dumps({**stored, **fingerprints}))
    catalog.joins = _infer_joins(catalog)
    from ocientai.services.audit import enrich_profile
    for table in catalog.tables:
        enrich_profile(table)
    store.save_catalog(catalog)
    store.log_run("profiling", "ok",
                  f"{len(todo)} profiled, {len(skipped)} skipped (unchanged), "
                  f"{len(catalog.joins)} joins")
    catalog.profile_stats = {"profiled": [t.name for t in todo],
                             "skipped": skipped, "workers": workers}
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


def run_glossary(store, catalog: Catalog | None = None, adapter=None,
                 config: AppConfig | None = None) -> list[GlossaryTerm]:
    catalog = catalog or store.load_catalog()
    if catalog is None:
        raise RuntimeError("run metadata first")
    terms = generate_glossary(catalog)
    store.save_glossary(terms)
    from ocientai.services.metrics import seed_metrics
    store.save_metrics(seed_metrics(catalog))
    if adapter is not None and config is not None:
        seed_table_examples(adapter, store, catalog, config)
    store.log_run("glossary", "ok", f"{len(terms)} terms")
    return store.load_glossary()


NUMERIC_TYPES = ("INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "DOUBLE", "LONG", "NUMBER")
TEXT_TYPES = ("CHAR", "TEXT", "STRING", "VARCHAR")
DIMENSION_HINTS = ("status", "category", "city", "segment", "channel", "type",
                   "device", "state", "country", "region")


def _quote(adapter, name: str) -> str:
    dialect = getattr(adapter, "dialect", "")
    if dialect == "mysql":
        return f"`{name}`"
    if dialect == "tsql":
        return f"[{name}]"
    if dialect == "mongodb":
        return name
    return f'"{name}"'


def _is_numeric(col) -> bool:
    return any(t in (col.data_type or "").upper() for t in NUMERIC_TYPES) \
        and not col.is_primary_key and not col.name.endswith("_id")


def _dimension_columns(table) -> list:
    dims = []
    for col in table.columns:
        if col.is_primary_key or col.pii_tag or col.name.endswith("_id"):
            continue
        is_text = any(t in (col.data_type or "").upper() for t in TEXT_TYPES)
        low_card = col.distinct_count is not None and 1 < col.distinct_count <= 50
        if is_text or low_card:
            rank = next((i for i, h in enumerate(DIMENSION_HINTS) if h in col.name), 99)
            dims.append((rank, col))
    return [c for _, c in sorted(dims, key=lambda x: x[0])]


def table_example_candidates(adapter, table) -> list[tuple[str, str]]:
    """Template few-shot candidates for one table (verified before storing)."""
    tname = _quote(adapter, table.name)
    human = _humanise(table.name)
    dims = _dimension_columns(table)
    numerics = [c for c in table.columns if _is_numeric(c)]
    candidates = [(f"how many rows are in {human}?",
                   f"SELECT COUNT(*) AS total FROM {tname}")]
    if dims and numerics:
        d, n = dims[0], numerics[0]
        candidates.append((
            f"total {_humanise(n.name)} by {_humanise(d.name)} in {human}",
            f"SELECT {_quote(adapter, d.name)}, SUM({_quote(adapter, n.name)}) AS total "
            f"FROM {tname} GROUP BY {_quote(adapter, d.name)} ORDER BY total DESC LIMIT 10"))
    if dims:
        d = dims[0]
        candidates.append((
            f"top 5 {_humanise(d.name)} values in {human} by count",
            f"SELECT {_quote(adapter, d.name)}, COUNT(*) AS total FROM {tname} "
            f"GROUP BY {_quote(adapter, d.name)} ORDER BY total DESC LIMIT 5"))
    if numerics:
        n = numerics[0]
        candidates.append((
            f"what is the total {_humanise(n.name)} in {human}?",
            f"SELECT SUM({_quote(adapter, n.name)}) AS total FROM {tname}"))
        candidates.append((
            f"average {_humanise(n.name)} in {human}",
            f"SELECT AVG({_quote(adapter, n.name)}) AS average FROM {tname}"))
    if len(dims) > 1:
        d = dims[1]
        candidates.append((
            f"count of {human} by {_humanise(d.name)}",
            f"SELECT {_quote(adapter, d.name)}, COUNT(*) AS total FROM {tname} "
            f"GROUP BY {_quote(adapter, d.name)} ORDER BY total DESC LIMIT 10"))
    return candidates


def seed_table_examples(adapter, store, catalog: Catalog, config: AppConfig,
                        tables: list[str] | None = None) -> dict:
    """Generate config.examples_per_table execution-verified examples per table.

    Old seed examples for a table are replaced (feedback/approved examples are
    untouched). Returns {table: count_seeded}. Dynamic retrieval per question
    still takes top_k_examples from the whole pool.
    """
    per_table = max(0, int(getattr(config, "examples_per_table", 3)))
    seeded = {}
    for table in catalog.tables:
        if table.kind not in ("table", "collection"):
            continue
        if tables is not None and table.name not in tables:
            continue
        store.delete_seed_examples(table.name)
        kept = 0
        for question, sql in table_example_candidates(adapter, table):
            if kept >= per_table:
                break
            try:  # execution-checked: only verified SQL becomes a few-shot
                adapter.execute_readonly(sql, 5, config.query_timeout_seconds)
            except Exception:
                continue
            store.add_example(question, sql, source="seed_table", table=table.name)
            kept += 1
        seeded[table.name] = kept
    return seeded


def run_all(adapter, store, config: AppConfig) -> dict:
    catalog = run_metadata(adapter, store)
    catalog = run_profiling(adapter, store, config)
    glossary = run_glossary(store, catalog, adapter=adapter, config=config)
    store.log_run("all", "ok")
    return {"tables": len(catalog.tables), "joins": len(catalog.joins),
            "glossary_terms": len(glossary), "examples": len(store.examples()),
            "examples_by_table": store.examples_by_table(),
            "metrics": len(store.load_metrics())}


# --- granular refresh: table / column / values (other tables untouched) ---

def _stored_catalog(store) -> Catalog:
    catalog = store.load_catalog()
    if catalog is None:
        raise RuntimeError("run metadata first")
    return catalog


def _get_table(catalog: Catalog, name: str):
    table = catalog.table(name)
    if table is None:
        raise ValueError(f"unknown table: {name}")
    return table


def refresh_table(adapter, store, config: AppConfig, table_name: str) -> dict:
    """Refresh ONE table: metadata + profiling + glossary + metrics + examples."""
    catalog = _stored_catalog(store)
    fresh = adapter.fetch_catalog()
    fresh_table = fresh.table(table_name)
    if fresh_table is None:
        raise ValueError(f"unknown table: {table_name}")
    catalog.tables = [fresh_table if t.name == fresh_table.name else t
                      for t in catalog.tables]
    if fresh_table not in catalog.tables:
        catalog.tables.append(fresh_table)
    _profile_one(adapter, fresh_table, config)
    catalog.joins = [j for j in catalog.joins
                     if fresh_table.name not in (j.left_table, j.right_table)]
    catalog.joins += [j for j in _infer_joins(catalog)
                      if fresh_table.name in (j.left_table, j.right_table)]
    store.save_catalog(catalog)
    store.delete_glossary_for_table(fresh_table.name)
    single = Catalog(database=catalog.database, adapter=catalog.adapter,
                     tables=[fresh_table])
    store.save_glossary(generate_glossary(single))
    from ocientai.services.metrics import seed_metrics
    store.save_metrics(seed_metrics(single))
    seeded = seed_table_examples(adapter, store, catalog, config,
                                 tables=[fresh_table.name])
    store.log_run("refresh_table", "ok", fresh_table.name)
    return {"scope": "table", "table": fresh_table.name,
            "row_count": fresh_table.row_count,
            "columns": len(fresh_table.columns),
            "examples_seeded": seeded.get(fresh_table.name, 0)}


def refresh_column(adapter, store, config: AppConfig, table_name: str,
                   column_name: str) -> dict:
    """Refresh ONE column's profiling (distinct/null/min/max/values) only."""
    catalog = _stored_catalog(store)
    table = _get_table(catalog, table_name)
    col = table.column(column_name)
    if col is None:
        raise ValueError(f"unknown column: {table_name}.{column_name}")
    _profile_one(adapter, table, config, columns=[col.name])
    store.save_catalog(catalog)
    single = Catalog(database=catalog.database, adapter=catalog.adapter, tables=[table])
    store.save_glossary([t for t in generate_glossary(single)
                         if t.maps_to == f"{table.name}.{col.name}"])
    store.log_run("refresh_column", "ok", f"{table.name}.{col.name}")
    return {"scope": "column", "table": table.name, "column": col.name,
            "distinct_count": col.distinct_count, "null_pct": col.null_pct,
            "min_value": col.min_value, "max_value": col.max_value,
            "distinct_values": col.distinct_values}


def refresh_values(adapter, store, config: AppConfig, table_name: str,
                   column_name: str | None = None) -> dict:
    """Values-only refresh: distinct/sample/min/max values, metadata untouched.

    With no column, refreshes values for every column of the one table.
    """
    catalog = _stored_catalog(store)
    table = _get_table(catalog, table_name)
    names = [column_name] if column_name else [c.name for c in table.columns]
    for name in names:
        if table.column(name) is None:
            raise ValueError(f"unknown column: {table_name}.{name}")
    profile = adapter.profile_table(table.name, config.sample_rows, columns=names)
    refreshed = {}
    for name in names:
        col = table.column(name)
        stats = profile["columns"].get(col.name)
        if not stats:
            continue
        col.pii_tag = _pii_tag(col.name)
        keep = (stats["distinct_count"] is not None
                and stats["distinct_count"] <= config.distinct_value_cap
                and (config.store_pii_values or not col.pii_tag))
        col.distinct_values = stats["distinct_values"][:config.distinct_value_cap] if keep else []
        col.sample_values = [] if col.pii_tag and not config.store_pii_values else stats["sample_values"]
        col.min_value, col.max_value = stats["min_value"], stats["max_value"]
        refreshed[col.name] = col.distinct_values
    store.save_catalog(catalog)
    store.log_run("refresh_values", "ok",
                  f"{table.name}.{column_name}" if column_name else table.name)
    return {"scope": "values", "table": table.name,
            "column": column_name, "values": refreshed}
