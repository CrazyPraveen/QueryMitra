"""Dialect normalisation for generated SQL.

Composers are dialect-aware where they know the target, but several
template paths (mock heuristics, planner transforms, offline
templates) were written in SQLite spelling.  Rather than letting
``substr(CAST(x AS TEXT),1,7)`` reach MySQL/TiDB and fail at
execution, translate the small closed set of SQLite-isms this
codebase emits into the target dialect.  Only exact, well-known
shapes are rewritten; anything else passes through untouched.
"""
import re

_MYSQL = ("mysql", "mariadb")
_PG = ("postgres", "postgresql", "ocient", "duckdb", "redshift",
       "snowflake", "bigquery")

# substr(CAST(<expr> AS TEXT), 1, N) date buckets
_SUBSTR_CAST = re.compile(
    r"substr\(\s*CAST\(\s*([\w.]+)\s+AS\s+TEXT\s*\)\s*,\s*(\d+)\s*,\s*"
    r"(\d+)\s*\)", re.I)
# substr(<expr>, 1, N) on a date-ish column (synthdata/templates)
_SUBSTR_PLAIN = re.compile(
    r"substr\(\s*([\w.]+)\s*,\s*1\s*,\s*(4|7|10|13)\s*\)", re.I)
_STRFTIME = re.compile(
    r"strftime\(\s*'([^']+)'\s*,\s*([\w.]+)\s*\)", re.I)

_MYSQL_FMT = {(1, 4): "%Y", (1, 7): "%Y-%m", (1, 10): "%Y-%m-%d",
              (1, 13): "%Y-%m-%d %H", (6, 2): "%m", (12, 2): "%H"}
_PG_FMT = {(1, 4): "YYYY", (1, 7): "YYYY-MM", (1, 10): "YYYY-MM-DD",
           (1, 13): "YYYY-MM-DD HH24", (6, 2): "MM", (12, 2): "HH24"}


def normalise_sql(sql: str, dialect: str) -> str:
    """Translate SQLite-spelled generated SQL to ``dialect``."""
    if not sql:
        return sql
    dialect = (dialect or "").lower()
    if dialect in ("sqlite", "ansi", ""):
        return sql
    out = sql
    if dialect in _MYSQL:
        def _sub(m):
            fmt = _MYSQL_FMT.get((int(m.group(2)), int(m.group(3))))
            return (f"DATE_FORMAT({m.group(1)}, '{fmt}')" if fmt
                    else f"SUBSTRING(CAST({m.group(1)} AS CHAR), "
                         f"{m.group(2)}, {m.group(3)})")
        out = _SUBSTR_CAST.sub(_sub, out)
        out = _SUBSTR_PLAIN.sub(
            lambda m: f"DATE_FORMAT({m.group(1)}, "
                      f"'{_MYSQL_FMT[(1, int(m.group(2)))]}')", out)
        out = _STRFTIME.sub(
            lambda m: f"DATE_FORMAT({m.group(2)}, '{m.group(1)}')", out)
        out = re.sub(r"\bCAST\((.+?)\s+AS\s+INTEGER\s*\)",
                     r"CAST(\1 AS SIGNED)", out, flags=re.I)
        out = re.sub(r"\bCAST\((.+?)\s+AS\s+TEXT\s*\)",
                     r"CAST(\1 AS CHAR)", out, flags=re.I)
        out = re.sub(r"\bCAST\((.+?)\s+AS\s+REAL\s*\)",
                     r"CAST(\1 AS DECIMAL(20,4))", out, flags=re.I)
        # SQLite quarter bucket: DATE_FORMAT(x,'%Y') || '-Q' || CAST(...)
        out = re.sub(
            r"DATE_FORMAT\(([\w.]+), '%Y'\)\s*\|\|\s*'-Q'\s*\|\|\s*"
            r"CAST\(\(CAST\(DATE_FORMAT\(\1, '%m'\) AS SIGNED\)"
            r"\s*-\s*1\)\s*/\s*3\s*\+\s*1\s+AS\s+CHAR\)",
            r"CONCAT(YEAR(\1), '-Q', QUARTER(\1))", out)
        out = re.sub(r"\bdate\('now',\s*'-(\d+)\s+"
                     r"(day|week|month|year)s?'\)",
                     lambda m: f"DATE_SUB(CURRENT_DATE, INTERVAL "
                               f"{m.group(1)} {m.group(2).upper()})",
                     out, flags=re.I)
        return out
    if dialect in _PG:
        def _sub_pg(m):
            fmt = _PG_FMT.get((int(m.group(2)), int(m.group(3))))
            return (f"TO_CHAR({m.group(1)}, '{fmt}')" if fmt
                    else f"SUBSTRING(CAST({m.group(1)} AS TEXT) FROM "
                         f"{m.group(2)} FOR {m.group(3)})")
        out = _SUBSTR_CAST.sub(_sub_pg, out)
        out = _SUBSTR_PLAIN.sub(
            lambda m: f"TO_CHAR({m.group(1)}, "
                      f"'{_PG_FMT[(1, int(m.group(2)))]}')", out)
        return out
    return out
