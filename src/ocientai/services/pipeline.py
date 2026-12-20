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
from ocientai.services.tuning import tune, tune_dict, tune_list
log = get_logger('pipeline')

PII_PATTERNS = {
    name: re.compile(tune("pipeline", f"pii_{name}_pattern", default), re.I)
    for name, default in (
        ("email", r"e[-_]?mail"),
        ("phone", r"phone|mobile|contact_no"),
        ("name", r"(^|_)(full_?name|first_?name|last_?name|customer_name|person)"),
        ("address", r"address|street|pincode|zip"),
        ("government_id", r"aadhaar|pan_no|ssn|passport"),
        ("payment", r"card_no|account_no|iban|upi"))}
def synonyms_map(tenant_id: str = "") -> dict:
    """Glossary seed synonyms from config/synonyms.toml (hot-reloaded)."""
    from ocientai.services.rules_config import load_rules
    return dict(load_rules("synonyms", tenant_id)
                .get("glossary_synonyms", {}) or {})


SYNONYMS = synonyms_map()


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
                        col.approx_distinct_count = getattr(oc, "approx_distinct_count", None)
                        col.approx_quantiles = getattr(oc, "approx_quantiles", {}) or {}
                        col.approx_stats_meta = getattr(oc, "approx_stats_meta", {}) or {}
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


def _sketches_enabled(config: AppConfig) -> bool:
    """[scale] sketches flag (default on); tolerant of older config objects."""
    flag = getattr(config, "scale_flag", None)
    if callable(flag):
        return bool(flag("sketches", True))
    return True


def _apply_sketches(col, stats: dict, config: AppConfig) -> None:
    """HLL distinct + t-digest-lite quantiles from profile sample values.

    Stored only in labelled ``approx_*`` fields; exact profile stats are
    untouched. Raw sample values are preferred when an adapter provides
    them (``sketch_values``/``sample_values_all``/``values``); otherwise
    the distinct+sample values already fetched are used and the meta
    records that source, since quantiles over distinct values are
    unweighted. PII columns are skipped unless PII values may be stored.
    Sketch failures never break profiling.
    """
    col.approx_distinct_count = None
    col.approx_quantiles = {}
    col.approx_stats_meta = {}
    if not _sketches_enabled(config):
        return
    if col.pii_tag and not config.store_pii_values:
        log.debug("sketches skipped for PII column %s", col.name)
        return
    raw = None
    for key in ("sketch_values", "sample_values_all", "raw_sample_values", "values"):
        if stats.get(key):
            raw = list(stats[key])
            source = key
            break
    if raw is None:
        seen: set = set()
        raw = []
        for value in list(stats.get("distinct_values") or []) + \
                list(stats.get("sample_values") or []):
            marker = (type(value).__name__, repr(value))
            if marker not in seen:
                seen.add(marker)
                raw.append(value)
        source = "distinct_values+sample_values"
    if not raw:
        return
    cap = 100_000
    if len(raw) > cap:
        log.debug("sketch input for %s truncated %d -> %d values",
                  col.name, len(raw), cap)
        raw = raw[:cap]
    try:
        from ocientai.services.sketches import profile_sketches
        result = profile_sketches(raw)
    except Exception as exc:
        log.warning("sketch profiling failed for %s: %s", col.name, exc)
        return
    col.approx_distinct_count = result["approx_distinct_count"]
    col.approx_quantiles = result["approx_quantiles"]
    col.approx_stats_meta = {
        "approx": True,
        "method": result["method"],
        "source": source,
        "sample_size": result["sample_size"],
        "numeric_sample_size": result["numeric_sample_size"],
    }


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
        _apply_sketches(col, stats, config)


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

    def _profile_guarded(table) -> tuple[str, str | None]:
        # One bad table (timeout, permission, dropped mid-run) must not
        # discard every other table's profile or 500 the whole startup.
        try:
            _profile_one(adapter, table, config)
            return table.name, None
        except Exception as exc:
            log.warning("profiling failed for %s: %s", table.name, exc)
            return table.name, str(exc)[:200]

    if workers > 1 and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="profile") as pool:
            outcomes = list(pool.map(_profile_guarded, todo))
    else:
        outcomes = [_profile_guarded(table) for table in todo]
    profile_errors = {name: err for name, err in outcomes if err}
    if todo and len(profile_errors) == len(todo):
        raise RuntimeError(
            f"profiling failed for every table: {profile_errors}")
    if fingerprints:
        store.set_preference("profile_fingerprints",
                             json.dumps({**stored, **fingerprints}))
    catalog.joins = _infer_joins(catalog)
    from ocientai.services.audit import enrich_profile
    for table in catalog.tables:
        enrich_profile(table)
    store.save_catalog(catalog)
    store.log_run("profiling", "degraded" if profile_errors else "ok",
                  f"{len(todo) - len(profile_errors)} profiled, "
                  f"{len(skipped)} skipped (unchanged), "
                  f"{len(profile_errors)} failed, {len(catalog.joins)} joins")
    catalog.profile_stats = {
        "profiled": [t.name for t in todo if t.name not in profile_errors],
        "skipped": skipped, "workers": workers, "errors": profile_errors}
    return catalog


def _humanise(name: str) -> str:
    return name.replace("_", " ").strip()


# Business synonyms attach only when a trigger word is actually in the
# catalog: a hospital bill_amount must not acquire "revenue" as a synonym,
# while orders.total_amount (order in catalog) may.
_BUSINESS_SYNONYM_TRIGGERS = {
    k: set(v) for k, v in tune_dict("pipeline", "business_synonym_triggers", {
        "revenue": ["revenue", "sales", "order"],
        "sales": ["sales", "revenue", "order"],
        "sale": ["sale", "sales", "order"],
        "profit": ["profit", "revenue", "sales"],
        "purchase": ["purchase", "order"],
        "transaction": ["transaction", "order", "payment"],
        "client": ["client", "customer"],
        "buyer": ["buyer", "customer", "order"]}).items()}


def _catalog_tokens(catalog: Catalog) -> set:
    tokens = set()
    for table in catalog.tables:
        for name in [table.name] + [c.name for c in table.columns]:
            tokens.update(w[:-1] if w.endswith("s") else w
                          for w in name.lower().split("_") if w)
    return tokens


def _gated_synonyms(synonyms, catalog_tokens: set) -> list:
    return [s for s in synonyms
            if s.lower() not in _BUSINESS_SYNONYM_TRIGGERS
            or _BUSINESS_SYNONYM_TRIGGERS[s.lower()] & catalog_tokens]


def generate_glossary(catalog: Catalog) -> list[GlossaryTerm]:
    """Catalog-derived glossary: entity + column terms for every table/
    column, plus a ``total <column>`` metric term for every numeric
    non-key column (any domain — bed_days, marks, amount alike).
    No term or business synonym is invented for words the catalog
    does not contain."""
    terms: list[GlossaryTerm] = []
    catalog_tokens = _catalog_tokens(catalog)
    # Column names repeated across tables need table-qualified metric terms,
    # otherwise de-duplication would silently drop all but the first.
    col_counts: dict = {}
    for table in catalog.tables:
        for col in table.columns:
            col_counts[col.name.lower()] = col_counts.get(col.name.lower(), 0) + 1
    for table in catalog.tables:
        singular = table.name[:-1] if table.name.endswith("s") else table.name
        terms.append(GlossaryTerm(
            term=_humanise(singular), kind="entity", maps_to=table.qualified,
            definition=f"Records in the {table.name} table"
                       + (f" ({table.row_count} rows)" if table.row_count else "") + ".",
            synonyms=_gated_synonyms(SYNONYMS.get(singular, []),
                                     catalog_tokens)))
        for col in table.columns:
            words = col.name.split("_")
            synonyms = _gated_synonyms(
                sorted({s for w in words for s in SYNONYMS.get(w, [])}),
                catalog_tokens)
            definition = f"{_humanise(col.name)} of a {_humanise(singular)} ({col.data_type or 'value'})"
            if col.distinct_values:
                definition += f"; values include {', '.join(map(str, col.distinct_values[:6]))}"
            terms.append(GlossaryTerm(term=_humanise(col.name), definition=definition + ".",
                                      synonyms=synonyms, maps_to=f"{table.name}.{col.name}"))
            if _is_numeric(col) and not col.name.lower().endswith(
                    ("_type", "_status", "_flag", "_code", "_category")):
                qualifier = (f"{_humanise(singular)} "
                             if col_counts.get(col.name.lower(), 0) > 1 else "")
                terms.append(GlossaryTerm(
                    term=f"total {qualifier}{_humanise(col.name)}",
                    kind="metric",
                    definition=f"Sum of {col.name} across {table.name}.",
                    synonyms=_gated_synonyms(
                        [f"sum of {_humanise(col.name)}", "revenue", "sales"]
                        if "amount" in col.name
                        else [f"sum of {_humanise(col.name)}"],
                        catalog_tokens),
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


NUMERIC_TYPES = tuple(tune_list("pipeline", "numeric_types",
    ["INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "DOUBLE", "LONG", "NUMBER"]))
TEXT_TYPES = tuple(tune_list("pipeline", "text_types",
    ["CHAR", "TEXT", "STRING", "VARCHAR"]))
DIMENSION_HINTS = tuple(tune_list("pipeline", "dimension_hints",
    ["status", "category", "city", "segment", "channel", "type",
     "device", "state", "country", "region"]))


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


def _time_column(table):
    if table.time_key:
        col = table.column(table.time_key)
        if col:
            return col
    for col in table.columns:
        dtype = (col.data_type or "").upper()
        if any(t in dtype for t in ("DATE", "TIME", "TIMESTAMP")) or \
                col.name.endswith(("_at", "_ts", "_date", "_time")):
            return col
    return None


def _literal(value) -> str:
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _template_question(templates, human, idx, fallback, **kw):
    try:
        return templates[idx].format(table=human, **kw)
    except Exception:
        return fallback


def _candidates_head(adapter, human, tname, dims, numerics, templates):
    q = lambda c: _quote(adapter, c.name)  # noqa: E731
    candidates: list[tuple[str, str]] = [
        (_template_question(templates, human, 0,
                            f"how many rows are in {human}?"),
         f"SELECT COUNT(*) AS total FROM {tname}")]
    if dims:
        d = dims[0]
        candidates.append((
            f"top 5 {_humanise(d.name)} values in {human} by count",
            f"SELECT {q(d)}, COUNT(*) AS total FROM {tname} "
            f"GROUP BY {q(d)} ORDER BY total DESC LIMIT 5"))
        candidates.append((
            f"how many distinct {_humanise(d.name)} values are in {human}?",
            f"SELECT COUNT(DISTINCT {q(d)}) AS distinct_values FROM {tname}"))
    if dims and numerics:
        d, n = dims[0], numerics[0]
        candidates.append((
            f"total {_humanise(n.name)} by {_humanise(d.name)} in {human}",
            f"SELECT {q(d)}, SUM({q(n)}) AS total FROM {tname} "
            f"GROUP BY {q(d)} ORDER BY total DESC LIMIT 10"))
    return candidates


def _candidates_filter_trend(adapter, table, human, tname, dims):
    q = lambda c: _quote(adapter, c.name)  # noqa: E731
    candidates: list[tuple[str, str]] = []
    # filter by a real profiled value (non-PII only)
    for d in dims:
        values = [v for v in (d.distinct_values or [])
                  if v is not None and str(v) != ""]
        if values:
            candidates.append((
                f"how many {human} have {_humanise(d.name)} "
                f"{values[0]}?",
                f"SELECT COUNT(*) AS total FROM {tname} "
                f"WHERE {q(d)} = {_literal(values[0])}"))
            break
    tcol = _time_column(table)
    if tcol is not None:
        candidates.append((
            f"monthly trend of {human} count",
            f"SELECT SUBSTR(CAST({q(tcol)} AS VARCHAR), 1, 7) AS month, "
            f"COUNT(*) AS total FROM {tname} "
            f"GROUP BY SUBSTR(CAST({q(tcol)} AS VARCHAR), 1, 7) "
            f"ORDER BY month LIMIT 24"))
    return candidates, tcol


def _candidates_numeric_join(adapter, table, catalog, human, tname,
                             numerics):
    q = lambda c: _quote(adapter, c.name)  # noqa: E731
    candidates: list[tuple[str, str]] = []
    if numerics:
        n = numerics[0]
        candidates.append((
            f"average, minimum and maximum {_humanise(n.name)} in {human}",
            f"SELECT AVG({q(n)}) AS average, MIN({q(n)}) AS minimum, "
            f"MAX({q(n)}) AS maximum FROM {tname}"))
        candidates.append((
            f"top 10 {human} by {_humanise(n.name)}",
            f"SELECT * FROM {tname} ORDER BY {q(n)} DESC LIMIT 10"))
    # join example from the catalog join graph
    if catalog is not None:
        for join in catalog.joins:
            if table.name == join.left_table:
                other, mine, theirs = (join.right_table, join.left_column,
                                       join.right_column)
            elif table.name == join.right_table:
                other, mine, theirs = (join.left_table, join.right_column,
                                       join.left_column)
            else:
                continue
            candidates.append((
                f"count of {human} joined with {_humanise(other)}",
                f"SELECT COUNT(*) AS total FROM {tname} "
                f"JOIN {_quote(adapter, other)} "
                f"ON {tname}.{_quote(adapter, mine)} = "
                f"{_quote(adapter, other)}.{_quote(adapter, theirs)}"))
            break
    return candidates


def _candidates_nullable_recent(adapter, table, human, tname, tcol):
    q = lambda c: _quote(adapter, c.name)  # noqa: E731
    candidates: list[tuple[str, str]] = []
    nullable = sorted(
        (c for c in table.columns if c.nullable and not c.pii_tag
         and not c.is_primary_key and not c.name.endswith("_id")),
        key=lambda c: -(c.null_pct or 0))
    if nullable:
        c = nullable[0]
        candidates.append((
            f"how many {human} have missing {_humanise(c.name)}?",
            f"SELECT COUNT(*) AS missing FROM {tname} WHERE {q(c)} IS NULL"))
    order_col = tcol or next((c for c in table.columns
                              if c.is_primary_key), None)
    safe_cols = [c for c in table.columns if not c.pii_tag][:6]
    if order_col is not None and safe_cols:
        cols = ", ".join(q(c) for c in safe_cols)
        candidates.append((
            f"most recent 10 rows in {human}",
            f"SELECT {cols} FROM {tname} "
            f"ORDER BY {q(order_col)} DESC LIMIT 10"))
    return candidates


def _candidates_tail(adapter, human, tname, dims, numerics):
    q = lambda c: _quote(adapter, c.name)  # noqa: E731
    candidates: list[tuple[str, str]] = []
    for d in dims[1:]:
        candidates.append((
            f"count of {human} by {_humanise(d.name)}",
            f"SELECT {q(d)}, COUNT(*) AS total FROM {tname} "
            f"GROUP BY {q(d)} ORDER BY total DESC LIMIT 10"))
    if len(dims) > 1:
        d1, d2 = dims[0], dims[1]
        candidates.append((
            f"count of {human} by {_humanise(d1.name)} and "
            f"{_humanise(d2.name)}",
            f"SELECT {q(d1)}, {q(d2)}, COUNT(*) AS total FROM {tname} "
            f"GROUP BY {q(d1)}, {q(d2)} ORDER BY total DESC LIMIT 10"))
    if numerics and len(numerics) > 1:
        n = numerics[1]
        candidates.append((
            f"what is the total {_humanise(n.name)} in {human}?",
            f"SELECT SUM({q(n)}) AS total FROM {tname}"))
    return candidates


def _dedupe_candidates(candidates):
    # dedupe by question + normalised SQL
    seen, unique = set(), []
    for question, sql in candidates:
        key = (question.lower(), " ".join(sql.lower().split()))
        if key not in seen:
            seen.add(key)
            unique.append((question, sql))
    return unique


def table_example_candidates(adapter, table, catalog=None) -> list[tuple[str, str]]:
    """Diverse few-shot candidates for one table (verified before storing).

    Patterns, interleaved for diversity: count, group-by each dimension,
    distinct count, aggregate by dimension, filter by a real profiled
    value, monthly time trend, aggregate stats (avg/min/max), null
    check, recent rows, top-N by measure, and a join example when the
    catalog knows a join for this table. Execution verification in
    seed_table_examples drops anything the dialect rejects.
    """
    tname = _quote(adapter, table.name)
    human = _humanise(table.name)
    dims = _dimension_columns(table)
    numerics = [c for c in table.columns if _is_numeric(c)]
    from ocientai.services.rules_config import load_rules
    templates = load_rules("seeds").get("few_shot", {}) \
        .get("question_templates", []) or []
    candidates = _candidates_head(adapter, human, tname, dims, numerics,
                                  templates)
    filter_trend, tcol = _candidates_filter_trend(
        adapter, table, human, tname, dims)
    candidates += filter_trend
    candidates += _candidates_numeric_join(
        adapter, table, catalog, human, tname, numerics)
    candidates += _candidates_nullable_recent(
        adapter, table, human, tname, tcol)
    candidates += _candidates_tail(adapter, human, tname, dims, numerics)
    return _dedupe_candidates(candidates)


def seed_table_examples(adapter, store, catalog: Catalog, config: AppConfig,
                        tables: list[str] | None = None) -> dict:
    """Generate config.examples_per_table execution-verified examples per table.

    Old seed examples for a table are replaced (feedback/approved examples are
    untouched). Returns {table: count_seeded}. Dynamic retrieval per question
    still takes top_k_examples from the whole pool.
    """
    per_table = max(0, int(getattr(config, "examples_per_table", 10)))
    seeded = {}
    for table in catalog.tables:
        if table.kind not in ("table", "collection"):
            continue
        if tables is not None and table.name not in tables:
            continue
        # Verify replacements BEFORE deleting the old seeds: if the DB is
        # unreachable mid-startup, existing few-shots must survive instead
        # of being wiped to zero.
        verified: list[tuple[str, str]] = []
        seen_sql = set()
        for question, sql in table_example_candidates(adapter, table, catalog):
            norm = " ".join(sql.lower().split())
            if norm in seen_sql:
                continue
            seen_sql.add(norm)
            if len(verified) >= per_table:
                break
            try:  # execution-checked: only verified SQL becomes a few-shot
                adapter.execute_readonly(sql, 5, config.query_timeout_seconds)
            except Exception:
                continue
            verified.append((question, sql))
        if verified or per_table == 0:
            store.delete_seed_examples(table.name)
            for question, sql in verified:
                store.add_example(question, sql, source="seed_table",
                                  table=table.name)
        seeded[table.name] = len(verified)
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


def _table_profiled(table) -> bool:
    return table.row_count is not None and (
        not table.columns
        or any(c.distinct_count is not None for c in table.columns))


def catalog_status(catalog, examples: int = 0, glossary_terms: int = 0,
                   examples_required: bool = True) -> dict:
    """Is the stored catalog actually usable for questions?

    A catalog row alone is NOT ready: after a deploy the store can hold
    metadata with no profiling (row_count/distinct values empty) and no
    few-shot examples, which chat then reports as 'no schema'. Ready
    requires tables + every table/collection profiled + glossary +
    examples (unless examples are configured off)."""
    tables = list(catalog.tables) if catalog else []
    profilable = [t for t in tables if t.kind in ("table", "collection")]
    unprofiled = [t.name for t in profilable if not _table_profiled(t)]
    reasons = []
    if not tables:
        reasons.append("catalog_missing")
    if unprofiled:
        reasons.append("catalog_unprofiled")
    if tables and not glossary_terms:
        reasons.append("glossary_missing")
    if tables and examples_required and not examples:
        reasons.append("examples_missing")
    return {
        "ready": bool(tables) and not reasons,
        "degraded": bool(reasons) or not tables,
        "reasons": reasons,
        "tables": len(tables),
        "profiled_tables": len(profilable) - len(unprofiled),
        "unprofiled_tables": unprofiled,
        "examples": int(examples),
        "glossary_terms": int(glossary_terms),
    }


def store_catalog_status(store, config: AppConfig | None = None) -> dict:
    examples_required = True
    if config is not None:
        examples_required = int(
            getattr(config, "examples_per_table", 10) or 0) > 0
    count = getattr(store, "examples_count", None)
    examples = count() if callable(count) else len(store.examples())
    gcount = getattr(store, "glossary_count", None)
    glossary = gcount() if callable(gcount) else len(store.load_glossary())
    return catalog_status(store.load_catalog(), examples=examples,
                          glossary_terms=glossary,
                          examples_required=examples_required)


def ensure_catalog_ready(adapter, store, config: AppConfig) -> dict:
    """Startup repair: run only the missing pipeline stages.

    Missing catalog -> metadata; unprofiled tables -> profiling;
    missing glossary/examples -> glossary (which seeds execution-verified
    few-shot examples). A fully ready store is a no-op, so restarts with
    a persistent store stay fast. Raises if a stage fails; the caller
    owns retry/degraded state."""
    before = store_catalog_status(store, config)
    steps: list[str] = []
    if before["ready"]:
        return {"steps": steps, "before": before, "after": before}
    catalog = store.load_catalog()
    if catalog is None or not catalog.tables:
        catalog = run_metadata(adapter, store)
        steps.append("metadata")
    status = store_catalog_status(store, config)
    if status["unprofiled_tables"]:
        catalog = run_profiling(adapter, store, config)
        steps.append("profiling")
    status = store_catalog_status(store, config)
    if "glossary_missing" in status["reasons"] or \
            "examples_missing" in status["reasons"]:
        run_glossary(store, catalog, adapter=adapter, config=config)
        steps.append("glossary")
    after = store_catalog_status(store, config)
    store.log_run("startup_ensure", "ok" if after["ready"] else "degraded",
                  f"steps={','.join(steps) or 'none'} "
                  f"reasons={','.join(after['reasons']) or 'none'}")
    return {"steps": steps, "before": before, "after": after}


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
        _apply_sketches(col, stats, config)
        refreshed[col.name] = col.distinct_values
    store.save_catalog(catalog)
    store.log_run("refresh_values", "ok",
                  f"{table.name}.{column_name}" if column_name else table.name)
    return {"scope": "values", "table": table.name,
            "column": column_name, "values": refreshed}
