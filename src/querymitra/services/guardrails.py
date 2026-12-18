"""SQL guardrails: read-only validation, LIMIT injection, Ocient warnings.

Uses sqlglot AST checks when installed; falls back to strict token checks.
"""
import re

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|MERGE|"
    r"COPY|CALL|EXEC|EXECUTE|PRAGMA|ATTACH|VACUUM|REPLACE)\b", re.I)


def validate_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("empty SQL")
    if ";" in cleaned:
        raise ValueError("multiple statements are not allowed")
    head = cleaned.lstrip("(").split(None, 1)[0].upper()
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
        pass
    return cleaned


def apply_limit(sql: str, row_limit: int, dialect: str = "ansi") -> str:
    """Inject a dialect-correct row cap if the query has none.

    SQL Server: SELECT TOP n ...  |  Db2: ... FETCH FIRST n ROWS ONLY
    everything else: ... LIMIT n  (MongoDB translation handles its own)
    """
    if re.search(r"\b(LIMIT\s+\d+|TOP\s+\(?\d+|FETCH\s+FIRST\s+\d+)", sql, re.I):
        return sql
    if dialect == "tsql":
        return re.sub(r"\bSELECT\s+(DISTINCT\s+)?",
                      lambda m: f"SELECT {m.group(1) or ''}TOP {int(row_limit)} ",
                      sql, count=1, flags=re.I)
    if dialect == "db2":
        return f"{sql} FETCH FIRST {int(row_limit)} ROWS ONLY"
    if dialect == "mongodb":
        return sql
    return f"{sql} LIMIT {row_limit}"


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
