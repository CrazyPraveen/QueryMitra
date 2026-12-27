"""SQL guardrails: read-only validation, LIMIT injection, Ocient warnings.

Uses sqlglot AST checks when installed; falls back to strict token checks.
"""
import re

from ocientai.core.logging_setup import get_logger
log = get_logger("guardrails")

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|MERGE|"
    r"COPY|CALL|EXEC|EXECUTE|PRAGMA|ATTACH|VACUUM|REPLACE)\b", re.I)


def validate_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("empty SQL")
    if ";" in cleaned:
        raise ValueError("multiple statements are not allowed")
    parts = cleaned.lstrip("(").split(None, 1)
    if not parts:
        raise ValueError("could not parse SQL")
    head = parts[0].upper()
    if head not in ("SELECT", "WITH"):
        raise ValueError("only read-only SELECT/WITH queries are allowed")
    # ignore forbidden words inside string literals
    without_strings = re.sub(r"'[^']*'", "''", cleaned)
    match = FORBIDDEN.search(without_strings)
    if match:
        raise ValueError(f"forbidden keyword in query: {match.group(0).upper()}")
    try:
        import sqlglot  # optional dependency
        parsed = sqlglot.parse(cleaned)
        if len(parsed) != 1 or parsed[0] is None:
            raise ValueError("could not parse SQL")
    except ImportError:
        log.debug("sqlglot not installed; token-level SQL checks only")
    return cleaned


def _mask_strings(sql: str) -> str:
    """Blank string literals (same length) so cap regexes never
    rewrite a LIMIT/TOP that is data, not syntax."""
    return re.sub(r"'(?:[^']|'')*'", lambda m: "'" + " " * (len(m.group(0)) - 2) + "'", sql)


def apply_limit(sql: str, row_limit: int, dialect: str = "ansi") -> str:
    """Bound the result to at most row_limit rows, any dialect.

    Injects a dialect-correct cap when the query has none AND clamps
    an existing larger cap down to row_limit (LIMIT n / LIMIT off,n /
    LIMIT ALL / TOP n / FETCH FIRST n). A smaller existing cap is
    kept. Without the clamp an LLM/user-supplied LIMIT 2964624
    bypassed every row/byte budget downstream (512MB OOM class).
    sqlglot is optional in this project, so clamping is a careful
    token rewrite over string-masked SQL; it is idempotent."""
    cap = max(1, int(row_limit))
    if dialect == "mongodb":
        return sql
    masked = _mask_strings(sql)
    found = False
    edits: list[tuple[int, int, str]] = []

    def clamp(match, group=1):
        nonlocal found
        found = True
        value = match.group(group)
        if value is None:
            return
        if value.upper() == "ALL" or int(value) > cap:
            edits.append((match.start(group), match.end(group), str(cap)))

    # MySQL LIMIT offset, count -- count is the bound
    for m in re.finditer(r"\bLIMIT\s+(\d+)\s*,\s*(\d+|ALL)\b", masked, re.I):
        clamp(m, 2)
    if not found:
        for m in re.finditer(r"\bLIMIT\s+(\d+|ALL)\b", masked, re.I):
            clamp(m, 1)
    for m in re.finditer(r"\bTOP\s+\(?(\d+)\)?(?!\s*PERCENT)", masked, re.I):
        clamp(m, 1)
    for m in re.finditer(r"\bFETCH\s+(?:FIRST|NEXT)\s+(\d+)\s+ROWS?\b",
                         masked, re.I):
        clamp(m, 1)
    if found:
        for start, end, text in sorted(edits, reverse=True):
            sql = sql[:start] + text + sql[end:]
        return sql
    if dialect == "tsql":
        return re.sub(r"\bSELECT\s+(DISTINCT\s+)?",
                      lambda m: f"SELECT {m.group(1) or ''}TOP {cap} ",
                      sql, count=1, flags=re.I)
    if dialect == "db2":
        return f"{sql} FETCH FIRST {cap} ROWS ONLY"
    return f"{sql} LIMIT {cap}"


def ocient_warnings(sql: str, catalog) -> list[str]:
    """Warn when a big Ocient table is queried without TimeKey/Clustering filters."""
    warnings = []
    if catalog is None or catalog.adapter != "ocient":
        return warnings
    lowered = sql.lower()
    for table in catalog.tables:
        if table.name.lower() not in lowered:
            continue
        keys = ([table.time_key] if table.time_key else []) + list(table.clustering_key)
        if keys and not any(k.lower() in lowered.split("where", 1)[-1] for k in keys) \
                and "where" not in lowered:
            warnings.append(
                f"{table.name}: no filter on TimeKey/Clustering Key ({', '.join(keys)}) — "
                "this may scan many segments on Ocient.")
    return warnings


def _tables_in_sql(sql: str, catalog) -> list:
    lowered = re.sub(r"'[^']*'", "''", sql.lower())
    return [t for t in (catalog.tables if catalog else [])
            if re.search(r"\b" + re.escape(t.name.lower()) + r"\b", lowered)]


def _key_columns(table) -> list[str]:
    keys = ([table.time_key] if table.time_key else []) + list(table.clustering_key)
    keys += [c.name for c in table.columns if c.is_primary_key]
    for idx in table.indexes or []:
        cols = idx.get("columns") or []
        if isinstance(cols, str):
            cols = [c.strip() for c in cols.split(",")]
        keys += list(cols)
    return list(dict.fromkeys(k for k in keys if k))


def huge_table_guard(sql: str, catalog, config) -> dict:
    """Block/warn on dangerous queries against huge tables (config [guards]).

    Blocks SELECT * and (when require_key_filter) queries with no filter on a
    TimeKey/clustering/PK/indexed column. Aggregates without filters still get
    a warning + the normal row limit/timeout."""
    result = {"ok": True, "issues": [], "warnings": []}
    if catalog is None:
        return result
    threshold = int(config.guard_flag("huge_table_rows", 10_000_000))
    where = sql.lower().split("where", 1)[-1] if "where" in sql.lower() else ""
    for table in _tables_in_sql(sql, catalog):
        if not table.row_count or table.row_count < threshold:
            continue
        if config.guard_flag("block_select_star", True) and \
                re.search(r"select\s+(distinct\s+)?(\w+\.)?\*", sql, re.I):
            result["ok"] = False
            result["issues"].append(
                f"SELECT * blocked on huge table {table.name} "
                f"({table.row_count:,} rows) — name the columns you need.")
        keys = _key_columns(table)
        filtered = bool(where) and any(
            re.search(r"\b" + re.escape(k.lower()) + r"\b", where) for k in keys)
        if keys and not filtered:
            msg = (f"{table.name} has {table.row_count:,} rows and no filter on "
                   f"TimeKey/clustering/indexed column ({', '.join(keys[:5])}) — "
                   f"add a filter (e.g. a date range) to avoid a huge scan.")
            if config.guard_flag("require_key_filter", True):
                result["ok"] = False
                result["issues"].append(msg)
            else:
                result["warnings"].append(msg)
    return result


def explain_gate(adapter, sql: str, config) -> dict:
    """EXPLAIN cost gate where the adapter supports it (best-effort).

    Returns ok=False only when an estimated row count is found above the
    configured cap; adapters without EXPLAIN support pass through."""
    result = {"ok": True, "issues": [], "warnings": [], "estimated_rows": None}
    cap = int(config.guard_flag("max_estimated_rows", 50_000_000))
    if not config.guard_flag("explain_cost_gate", True) or cap <= 0:
        return result
    explain = getattr(adapter, "explain", None)
    if explain is None:
        return result
    try:
        plan = explain(sql)
    except Exception:
        return result  # EXPLAIN unsupported/failing must not block answers
    numbers = [int(n.replace(",", "")) for n in
               re.findall(r"(?:rows|cardinality|estimate)[^0-9]{0,12}([0-9][0-9,]*)",
                          str(plan), re.I)]
    if numbers:
        result["estimated_rows"] = max(numbers)
        if result["estimated_rows"] > cap:
            result["ok"] = False
            result["issues"].append(
                f"EXPLAIN estimates ~{result['estimated_rows']:,} rows scanned, "
                f"above the cap of {cap:,} — add filters or narrow the question.")
    return result
