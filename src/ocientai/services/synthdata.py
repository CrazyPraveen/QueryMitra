"""Synthetic text-to-SQL dataset generator (Phase 1 specialised model).

Template families are parameterised by the *catalog* — tables, dimension
columns and their profiled distinct values, numeric measures, time
columns, foreign keys and the join graph — never by a sample schema.
The same families generate training data for a commerce DB, a hospital
DB or an education DB, using only words those catalogs contain.
Candidates are paraphrased, wrapped in the four output intents, then
execution-filtered: only SQL that runs read-only and returns sane
results survives. Output is the exact chat-format SFT JSONL that
training/train_qlora.py consumes, plus synthetic DPO hard negatives
(inverted negation / dropped time filter / wrong aggregate column /
SELECT *) and dataset stats.

No LLM, no GPU, no extra deps — deterministic for a given seed, so the
dataset is reproducible and diff-able in git.
"""
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ocientai.adapters.llm_common import SYSTEM_PROMPT
from ocientai.domain.catalog import Catalog, Column, GlossaryTerm, Table
from ocientai.services import retrieval
from ocientai.services.guardrails import validate_sql
from ocientai.core.logging_setup import get_logger
from ocientai.services.pipeline import _infer_joins, _pii_tag, generate_glossary

log = get_logger('synthdata')

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUMERIC_TYPES = ("INT", "REAL", "DECIMAL", "FLOAT", "NUMERIC", "DOUBLE",
                  "LONG", "NUMBER")
# Dimension words used ONLY as absent-column clarify negatives, and only
# when the catalog does not contain them.
_ABSENT_DIMS = ("region", "salesperson", "satisfaction", "profit margin",
                "weather", "manager")


@dataclass
class Example:
    question: str
    intent: str                      # sql_only | answer | chart | table | clarify
    sql: str | None
    explanation: str
    family: str
    difficulty: str = "easy"         # easy | medium | hard
    chart: dict | None = None
    assumptions: list = field(default_factory=list)
    tags: list = field(default_factory=list)

    def assistant_json(self) -> str:
        return json.dumps({"intent": self.intent, "sql": self.sql,
                           "explanation": self.explanation,
                           "assumptions": self.assumptions, "chart": self.chart,
                           "confidence": 0.95 if self.sql else 0.4})


# ---------------------------------------------------------------- profiling
def _is_time_col(col: Column) -> bool:
    dtype = (col.data_type or "").upper()
    return any(t in dtype for t in ("DATE", "TIME", "TIMESTAMP")) or \
        col.name.lower().endswith(("_ts", "_date", "_at", "_time"))


def build_catalog(db_path: str) -> Catalog:
    """Introspect any SQLite DB + profiling values into a Catalog.

    TimeKey = first date/time column, Clustering Keys = foreign-key
    columns, joins inferred from primary-key name matches — all derived
    from the schema itself, for any domain."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    catalog = Catalog(database=Path(db_path).stem, adapter="sqlite")
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for name in names:
        if not _IDENT.match(name):
            continue
        table = Table(name=name, row_count=conn.execute(
            f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
        for _, col_name, col_type, _, _, pk in conn.execute(
                f'PRAGMA table_info("{name}")'):
            if not _IDENT.match(col_name):
                continue
            col = Column(name=col_name, data_type=col_type or "TEXT",
                         is_primary_key=bool(pk), pii_tag=_pii_tag(col_name))
            col.distinct_count = conn.execute(
                f'SELECT COUNT(DISTINCT "{col_name}") FROM "{name}"'
            ).fetchone()[0]
            if col.distinct_count <= 20 and not col.pii_tag and \
                    not col_name.lower().endswith("_name"):
                col.distinct_values = [r[0] for r in conn.execute(
                    f'SELECT DISTINCT "{col_name}" FROM "{name}" '
                    f'WHERE "{col_name}" IS NOT NULL ORDER BY 1 LIMIT 20')]
            col.min_value, col.max_value = conn.execute(
                f'SELECT MIN("{col_name}"), MAX("{col_name}") FROM "{name}"'
            ).fetchone()
            table.columns.append(col)
        time_col = next((c for c in table.columns if _is_time_col(c)), None)
        table.time_key = time_col.name if time_col else ""
        table.clustering_key = [c.name for c in table.columns
                                if c.name.lower().endswith("_id")
                                and not c.is_primary_key]
        catalog.tables.append(table)
    conn.close()
    catalog.joins = _infer_joins(catalog)
    return catalog


# ------------------------------------------------------- catalog role helpers
def _human(name: str) -> str:
    return name.replace("_", " ").strip()


def _esc(value) -> str:
    return str(value).replace("'", "''")


def _dims(table: Table) -> list[Column]:
    """Low-cardinality text dimensions with profiled values."""
    return [c for c in table.columns
            if not c.is_primary_key and not c.pii_tag
            and not c.name.lower().endswith("_id")
            and not _is_time_col(c)
            and 2 <= len([v for v in (c.distinct_values or [])
                          if isinstance(v, str) and v]) <= 20]


def _dim_values(col: Column) -> list:
    return [v for v in (col.distinct_values or [])
            if isinstance(v, str) and v]


def _numerics(table: Table) -> list[Column]:
    return [c for c in table.columns
            if not c.is_primary_key
            and not c.name.lower().endswith("_id")
            and any(t in (c.data_type or "").upper()
                    for t in _NUMERIC_TYPES)]


def _time_col(table: Table) -> Column | None:
    if table.time_key:
        col = table.column(table.time_key)
        if col:
            return col
    return next((c for c in table.columns if _is_time_col(c)), None)


def _fk_cols(table: Table) -> list[Column]:
    return [c for c in table.columns
            if c.name.lower().endswith("_id") and not c.is_primary_key]


def _label_col(table: Table) -> Column | None:
    """Human label for top-N: a *_name column, else PK, else first text."""
    return (next((c for c in table.columns
                  if c.name.lower().endswith("_name")), None)
            or next((c for c in table.columns if c.is_primary_key), None)
            or next((c for c in table.columns
                     if "TEXT" in (c.data_type or "").upper()
                     or "CHAR" in (c.data_type or "").upper()), None))


def _year_of(value) -> int | None:
    match = re.match(r"(\d{4})", str(value or ""))
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------- templates
def _q(text: str) -> str:
    return text[0].upper() + text[1:] + ("?" if not text.endswith("?") else "")


_AddFn = Callable[..., None]


def _make_add(ex: list[Example]) -> _AddFn:
    def add(question: str, sql: str | None, family: str,
            difficulty: str = "easy", tags: Iterable[str] = (),
            chart: dict | None = None, intent: str | None = None,
            explanation: str = "") -> None:
        ex.append(Example(question=question, intent=intent or "answer", sql=sql,
                          explanation=explanation or f"Answers: {question}",
                          family=family, difficulty=difficulty,
                          chart=chart, tags=list(tags)))
    return add


def _chart(label: str, x: str, y: str = "value",
           chart_type: str = "bar") -> dict:
    return {"chart_type": chart_type, "x": x, "y": y, "title": label.title()}


def _table_counts(add: _AddFn, table: Table) -> None:
    ent = _human(table.name)
    add(f"how many {ent} are there",
        f"SELECT COUNT(*) AS count FROM {table.name}",
        "count", tags=["count"])
    for col in _dims(table):
        dim = _human(col.name)
        for value in _dim_values(col):
            add(f"how many {ent} have {dim} {value}",
                f"SELECT COUNT(*) AS count FROM {table.name} "
                f"WHERE {col.name} = '{_esc(value)}'",
                "count_filter", tags=["filter", "value_grounding"])
        add(f"which {dim} values appear in {ent}",
            f"SELECT DISTINCT {col.name} FROM {table.name} "
            f"ORDER BY {col.name}", "distinct_list", tags=["distinct"])
    dims = _dims(table)
    for i, first in enumerate(dims):
        for second in dims[i + 1:]:
            for v1 in _dim_values(first)[:3]:
                for v2 in _dim_values(second)[:3]:
                    add(f"how many {ent} have {_human(first.name)} {v1} "
                        f"and {_human(second.name)} {v2}",
                        f"SELECT COUNT(*) AS count FROM {table.name} WHERE "
                        f"{first.name} = '{_esc(v1)}' AND "
                        f"{second.name} = '{_esc(v2)}'",
                        "count_filter2", tags=["filter", "value_grounding"])
    for fk in _fk_cols(table):
        add(f"how many distinct {_human(fk.name)} values are in {ent}",
            f"SELECT COUNT(DISTINCT {fk.name}) AS count FROM {table.name}",
            "distinct_count", "medium", ["distinct"])


def _table_aggregates(add: _AddFn, table: Table) -> None:
    ent = _human(table.name)
    dims, numerics = _dims(table), _numerics(table)
    for dim in dims:
        label = f"{ent} by {_human(dim.name)}"
        add(label, f"SELECT {dim.name}, COUNT(*) AS count FROM {table.name} "
                   f"GROUP BY {dim.name} ORDER BY count DESC",
            "group_by", tags=["aggregate", "group_by"],
            chart=_chart(label, dim.name, "count"))
        add(f"share of {ent} by {_human(dim.name)} as a percentage",
            f"SELECT {dim.name}, COUNT(*) AS count, "
            f"ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct "
            f"FROM {table.name} GROUP BY {dim.name} ORDER BY count DESC",
            "window", "hard", ["window", "aggregate"])
        threshold = max(1, (table.row_count or 10)
                        // max(2, len(_dim_values(dim)) * 2))
        add(f"{_human(dim.name)} values with more than {threshold} {ent}",
            f"SELECT {dim.name}, COUNT(*) AS count FROM {table.name} "
            f"GROUP BY {dim.name} HAVING COUNT(*) > {threshold} "
            f"ORDER BY count DESC",
            "having", "medium", ["group_by", "having"])
    for col in numerics:
        measure = _human(col.name)
        add(f"what is the total {measure} in {ent}",
            f"SELECT ROUND(SUM({col.name}), 2) AS total FROM {table.name}",
            "aggregate", tags=["aggregate", "glossary_metric"])
        add(f"what is the average {measure} in {ent}",
            f"SELECT ROUND(AVG({col.name}), 2) AS average FROM {table.name}",
            "aggregate", tags=["aggregate"])
        add(f"what is the maximum {measure} in {ent}",
            f"SELECT MAX({col.name}) AS maximum FROM {table.name}",
            "aggregate", tags=["aggregate"])
        for dim in dims[:3]:
            label = f"total {measure} by {_human(dim.name)} in {ent}"
            add(label,
                f"SELECT {dim.name}, ROUND(SUM({col.name}), 2) AS total "
                f"FROM {table.name} GROUP BY {dim.name} ORDER BY total DESC",
                "group_by", tags=["aggregate", "group_by"],
                chart=_chart(label, dim.name, "total"))
            add(f"average {measure} by {_human(dim.name)} in {ent}",
                f"SELECT {dim.name}, ROUND(AVG({col.name}), 2) AS average "
                f"FROM {table.name} GROUP BY {dim.name} "
                f"ORDER BY average DESC",
                "group_by", tags=["aggregate", "group_by"])
            for value in _dim_values(dim)[:4]:
                add(f"total {measure} in {ent} where "
                    f"{_human(dim.name)} is {value}",
                    f"SELECT ROUND(SUM({col.name}), 2) AS total "
                    f"FROM {table.name} WHERE {dim.name} = '{_esc(value)}'",
                    "aggregate_filter",
                    tags=["aggregate", "filter", "glossary_metric"])


def _table_ranges_bands(add: _AddFn, table: Table) -> None:
    ent = _human(table.name)
    for col in _numerics(table):
        lo, hi = col.min_value, col.max_value
        if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)) \
                or hi <= lo:
            continue
        measure = _human(col.name)
        q1, q3 = lo + (hi - lo) / 4, lo + 3 * (hi - lo) / 4
        add(f"how many {ent} have {measure} between {q1:.2f} and {q3:.2f}",
            f"SELECT COUNT(*) AS count FROM {table.name} "
            f"WHERE {col.name} >= {q1:.2f} AND {col.name} < {q3:.2f}",
            "range_filter", "medium", ["filter", "range"])
        mid1, mid2 = lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3
        add(f"{measure} bands in {ent}: how many are low, medium and high",
            f"SELECT CASE WHEN {col.name} < {mid1:.2f} THEN 'low' "
            f"WHEN {col.name} < {mid2:.2f} THEN 'medium' ELSE 'high' END "
            f"AS band, COUNT(*) AS count FROM {table.name} "
            f"GROUP BY band ORDER BY count DESC",
            "case_when", "hard", ["case", "group_by"])
        label = _label_col(table)
        if label is not None:
            for n in (5, 10):
                add(f"top {n} {ent} by {measure}",
                    f"SELECT {label.name}, {col.name} FROM {table.name} "
                    f"ORDER BY {col.name} DESC LIMIT {n}",
                    "top_n", "medium", ["top_n", "limit"])


def _table_time(add: _AddFn, table: Table, rng: random.Random) -> None:
    ent = _human(table.name)
    tcol = _time_col(table)
    if tcol is None:
        return
    year = _year_of(tcol.max_value) or _year_of(tcol.min_value)
    label = f"monthly {ent} trend"
    add(label, f"SELECT substr({tcol.name}, 1, 7) AS month, "
               f"COUNT(*) AS count FROM {table.name} "
               f"GROUP BY month ORDER BY month LIMIT 24",
        "time_bucket", "medium", ["timekey", "trend"],
        chart=_chart(label, "month", "count", "line"),
        explanation=f"Buckets on the {tcol.name} time column.")
    numerics = _numerics(table)
    if numerics:
        col = numerics[0]
        label = f"monthly total {_human(col.name)} trend in {ent}"
        add(label, f"SELECT substr({tcol.name}, 1, 7) AS month, "
                   f"ROUND(SUM({col.name}), 2) AS total FROM {table.name} "
                   f"GROUP BY month ORDER BY month LIMIT 24",
            "time_bucket", "medium", ["timekey", "trend", "glossary_metric"],
            chart=_chart(label, "month", "total", "line"))
    if year is None:
        return
    for month in range(1, 13):
        end = (f"{year}-{month + 1:02d}-01" if month < 12
               else f"{year + 1}-01-01")
        add(f"how many {ent} were recorded in {year}-{month:02d}",
            f"SELECT COUNT(*) AS count FROM {table.name} "
            f"WHERE {tcol.name} >= '{year}-{month:02d}-01' "
            f"AND {tcol.name} < '{end}'",
            "timekey_range", "medium", ["timekey", "date_range"],
            explanation=f"Filters on the {tcol.name} time column so "
                        "segments can be pruned.")
    for dim in _dims(table)[:2]:
        for value in _dim_values(dim)[:3]:
            add(f"{ent} with {_human(dim.name)} {value} by month in {year}",
                f"SELECT substr({tcol.name}, 1, 7) AS month, "
                f"COUNT(*) AS count FROM {table.name} "
                f"WHERE {dim.name} = '{_esc(value)}' "
                f"AND {tcol.name} >= '{year}-01-01' "
                f"AND {tcol.name} < '{year + 1}-01-01' "
                f"GROUP BY month ORDER BY month",
                "timekey_group_by", "medium",
                ["timekey", "group_by", "filter"])
    _table_time_clustering(add, table, tcol, year, rng)


def _table_time_clustering(add, table, tcol, year, rng) -> None:
    """Time + foreign-key (clustering) filter together: the fast path."""
    ent = _human(table.name)
    safe_cols = [c.name for c in table.columns if not c.pii_tag][:6]
    numerics = _numerics(table)
    for fk in _fk_cols(table)[:2]:
        ids = [v for v in (fk.distinct_values or [])
               if isinstance(v, int)]
        if not ids and isinstance(fk.min_value, int) \
                and isinstance(fk.max_value, int) \
                and fk.max_value > fk.min_value:
            ids = rng.sample(range(fk.min_value, fk.max_value + 1),
                             min(8, fk.max_value - fk.min_value + 1))
        for fk_id in ids[:8]:
            add(f"{ent} for {_human(fk.name)} {fk_id} in {year}",
                f"SELECT {', '.join(safe_cols)} FROM {table.name} "
                f"WHERE {fk.name} = {fk_id} "
                f"AND {tcol.name} >= '{year}-01-01' "
                f"AND {tcol.name} < '{year + 1}-01-01' "
                f"ORDER BY {tcol.name} LIMIT 100",
                "timekey_clustering", "medium",
                ["timekey", "clustering", "filter"],
                explanation=f"Filters on key {fk.name} and time "
                            f"column {tcol.name}.")
            if numerics:
                col = numerics[0]
                add(f"total {_human(col.name)} in {ent} for "
                    f"{_human(fk.name)} {fk_id} in {year}",
                    f"SELECT ROUND(SUM({col.name}), 2) AS total "
                    f"FROM {table.name} WHERE {fk.name} = {fk_id} "
                    f"AND {tcol.name} >= '{year}-01-01' "
                    f"AND {tcol.name} < '{year + 1}-01-01'",
                    "timekey_clustering", "medium",
                    ["timekey", "clustering", "aggregate"])


def _join_candidates(add: _AddFn, catalog: Catalog) -> None:
    for join in catalog.joins:
        left, right = catalog.table(join.left_table), \
            catalog.table(join.right_table)
        if left is None or right is None:
            continue
        on = f"l.{join.left_column} = r.{join.right_column}"
        lent, rent = _human(left.name), _human(right.name)
        numerics = _numerics(left)
        for dim in _dims(right)[:2]:
            label = f"{lent} by {rent} {_human(dim.name)}"
            add(label, f"SELECT r.{dim.name}, COUNT(*) AS count "
                       f"FROM {left.name} l JOIN {right.name} r ON {on} "
                       f"GROUP BY r.{dim.name} ORDER BY count DESC",
                "join_group_by", "medium", ["join", "aggregate", "group_by"],
                chart=_chart(label, dim.name, "count"))
            if numerics:
                col = numerics[0]
                label = (f"total {_human(col.name)} in {lent} by "
                         f"{rent} {_human(dim.name)}")
                add(label, f"SELECT r.{dim.name}, "
                           f"ROUND(SUM(l.{col.name}), 2) AS total "
                           f"FROM {left.name} l JOIN {right.name} r ON {on} "
                           f"GROUP BY r.{dim.name} ORDER BY total DESC",
                    "join_group_by", "medium",
                    ["join", "aggregate", "group_by"],
                    chart=_chart(label, dim.name, "total"))
                for value in _dim_values(dim)[:3]:
                    add(f"average {_human(col.name)} in {lent} where "
                        f"{rent} {_human(dim.name)} is {value}",
                        f"SELECT ROUND(AVG(l.{col.name}), 2) AS average "
                        f"FROM {left.name} l JOIN {right.name} r ON {on} "
                        f"WHERE r.{dim.name} = '{_esc(value)}'",
                        "join_aggregate_filter", "medium",
                        ["join", "aggregate", "filter"])
        label_col = _label_col(right)
        if label_col is not None:
            for n in (5, 10):
                add(f"top {n} {rent} by number of {lent}",
                    f"SELECT r.{label_col.name}, COUNT(*) AS count "
                    f"FROM {left.name} l JOIN {right.name} r ON {on} "
                    f"GROUP BY r.{label_col.name} "
                    f"ORDER BY count DESC LIMIT {n}",
                    "top_n_join", "medium", ["join", "top_n", "limit"])
                if numerics:
                    col = numerics[0]
                    add(f"top {n} {rent} by total {_human(col.name)} "
                        f"in {lent}",
                        f"SELECT r.{label_col.name}, "
                        f"ROUND(SUM(l.{col.name}), 2) AS total "
                        f"FROM {left.name} l JOIN {right.name} r ON {on} "
                        f"GROUP BY r.{label_col.name} "
                        f"ORDER BY total DESC LIMIT {n}",
                        "top_n_join", "medium", ["join", "top_n", "limit"])
        # anti-join: right rows with no matching left row
        safe = [c.name for c in right.columns if not c.pii_tag][:4]
        add(f"{rent} with no matching {lent}",
            f"SELECT {', '.join('r.' + c for c in safe)} "
            f"FROM {right.name} r LEFT JOIN {left.name} l ON {on} "
            f"WHERE l.{join.left_column} IS NULL LIMIT 100",
            "anti_join", "hard", ["join", "null"])
    _multi_join_candidates(add, catalog)


def _multi_join_candidates(add: _AddFn, catalog: Catalog) -> None:
    """Three-table shapes: one table joining to two others."""
    by_left: dict[str, list] = {}
    for join in catalog.joins:
        by_left.setdefault(join.left_table, []).append(join)
    for table_name, joins in by_left.items():
        if len(joins) < 2:
            continue
        table = catalog.table(table_name)
        numerics = _numerics(table) if table else []
        first, second = joins[0], joins[1]
        r1, r2 = catalog.table(first.right_table), \
            catalog.table(second.right_table)
        if table is None or r1 is None or r2 is None:
            continue
        base = (f"FROM {table.name} t "
                f"JOIN {r1.name} a ON t.{first.left_column} = "
                f"a.{first.right_column} "
                f"JOIN {r2.name} b ON t.{second.left_column} = "
                f"b.{second.right_column}")
        dims1, dims2 = _dims(r1), _dims(r2)
        if dims1 and dims2:
            add(f"{_human(table.name)} by {_human(r1.name)} "
                f"{_human(dims1[0].name)} and {_human(r2.name)} "
                f"{_human(dims2[0].name)}",
                f"SELECT a.{dims1[0].name}, b.{dims2[0].name}, "
                f"COUNT(*) AS count {base} "
                f"GROUP BY a.{dims1[0].name}, b.{dims2[0].name} "
                f"ORDER BY count DESC LIMIT 20",
                "join3_group_by", "hard", ["join3", "aggregate", "group_by"])
        if numerics and dims1 and dims2:
            col = numerics[0]
            for value in _dim_values(dims1[0])[:3]:
                add(f"total {_human(col.name)} in {_human(table.name)} "
                    f"by {_human(r2.name)} {_human(dims2[0].name)} where "
                    f"{_human(r1.name)} {_human(dims1[0].name)} is {value}",
                    f"SELECT b.{dims2[0].name}, "
                    f"ROUND(SUM(t.{col.name}), 2) AS total {base} "
                    f"WHERE a.{dims1[0].name} = '{_esc(value)}' "
                    f"GROUP BY b.{dims2[0].name} ORDER BY total DESC",
                    "join3_group_by", "hard",
                    ["join3", "aggregate", "filter"])


def _cte_candidates(add: _AddFn, table: Table) -> None:
    numerics, fks = _numerics(table), _fk_cols(table)
    if not numerics or not fks:
        return
    col, fk = numerics[0], fks[0]
    add(f"{_human(fk.name)} values whose total {_human(col.name)} in "
        f"{_human(table.name)} is above the average",
        f"WITH totals AS (SELECT {fk.name}, SUM({col.name}) AS total "
        f"FROM {table.name} GROUP BY {fk.name}) "
        f"SELECT {fk.name}, ROUND(total, 2) AS total FROM totals "
        f"WHERE total > (SELECT AVG(total) FROM totals) "
        f"ORDER BY total DESC LIMIT 50",
        "cte_subquery", "hard", ["cte", "subquery", "aggregate"])


def _clarify_candidates(add: _AddFn, catalog: Catalog,
                        ex: list[Example]) -> None:
    """Hard negatives: ambiguous / unanswerable -> clarify, never guess.
    Parameterised by catalog tables; absent-dimension negatives only for
    words the catalog does not contain."""
    tokens = set()
    for table in catalog.tables:
        tokens.update(_human(table.name).split())
        for col in table.columns:
            tokens.update(_human(col.name).split())
    questions = []
    for table in catalog.tables[:3]:
        ent = _human(table.name)
        questions += [(f"show me the best {ent}",
                       "Best by which measure, and how many?"),
                      (f"how are {ent} doing",
                       "Which measure and time period?"),
                      (f"top {ent}", "Top by what, and how many?")]
        if _time_col(table) is not None:
            questions.append((f"recent {ent}",
                              "How recent, and which columns?"))
    absent = [d for d in _ABSENT_DIMS
              if not set(d.split()) & tokens]
    for table in catalog.tables[:2]:
        numerics = _numerics(table)
        if numerics and absent:
            questions.append(
                (f"total {_human(numerics[0].name)} by {absent.pop(0)}",
                 "That dimension is not in the schema."))
    for question, why in questions:
        ex.append(Example(question=question, intent="clarify", sql=None,
                          explanation=why, family="hard_negative_clarify",
                          difficulty="hard", tags=["hard_negative", "clarify"],
                          assumptions=[why]))


def _paraphrase_candidates(ex: list[Example]) -> None:
    """Wording variants from generic swaps only (no domain synonyms)."""
    swaps = [("how many", "count of"), ("total", "overall"),
             ("average", "mean"), ("maximum", "highest"),
             (" by ", " per ")]
    variants = []
    for cand in list(ex):
        if cand.intent == "clarify":
            continue
        for old, new in swaps:
            if old in cand.question:
                variants.append(Example(
                    question=cand.question.replace(old, new, 1),
                    intent=cand.intent, sql=cand.sql,
                    explanation=cand.explanation, family=cand.family,
                    difficulty=cand.difficulty, chart=cand.chart,
                    assumptions=cand.assumptions,
                    tags=cand.tags + ["paraphrase"]))
                break
    ex.extend(variants)


def _scenario_column(add: _AddFn, table, col, numeric) -> None:
    vals = _dim_values(col)
    if not (2 <= len(vals) <= 20) or col.is_primary_key:
        return
    dim, ent = _human(col.name), _human(table.name)
    a, b = vals[0], vals[1]
    add(f"Get me {ent} and its sum of {ent}. All {ent} should be "
        f"unique values. Club up them by {dim} and list out "
        f"top 10. {dim} must not be in {a} and {b}.",
        f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
        f"WHERE {col.name} NOT IN ('{_esc(a)}', '{_esc(b)}') "
        f"GROUP BY {col.name} ORDER BY count DESC LIMIT 10",
        "scenario_negation_group_top", "hard",
        ("negation", "group", "top", "unique"))
    add(f"{ent} by {dim} excluding {a}. Top 5.",
        f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
        f"WHERE {col.name} NOT IN ('{_esc(a)}') "
        f"GROUP BY {col.name} ORDER BY count DESC LIMIT 5",
        "scenario_negation_group_top", "medium",
        ("negation", "group", "top"))
    add(f"Count of {ent} for every {dim}",
        f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
        f"GROUP BY {col.name} ORDER BY count DESC",
        "scenario_quantifier", "easy", ("quantifier", "group"))
    add(f"Bottom 3 {dim} by number of {ent}",
        f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
        f"GROUP BY {col.name} ORDER BY count ASC LIMIT 3",
        "scenario_ranking", "medium", ("ranking", "bottom"))
    add(f"Distinct values of {dim} in {ent} with count and "
        f"list few samples",
        f"SELECT {col.name} AS value, COUNT(*) AS count "
        f"FROM {table.name} GROUP BY {col.name} ORDER BY count DESC",
        "scenario_distinct", "medium", ("distinct",))
    add(f"{ent} by {dim}, not {a}, {b} instead",
        f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
        f"WHERE {col.name} = '{_esc(b)}' GROUP BY {col.name}",
        "scenario_correction", "hard", ("correction",))
    if numeric:
        m = numeric[0]
        lo, hi = m.min_value, m.max_value
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) \
                and hi > lo:
            q1, q3 = lo + (hi - lo) / 4, lo + 3 * (hi - lo) / 4
            add(f"How many {ent} with {_human(m.name)} "
                f"between {q1:.2f} and {q3:.2f}?",
                f"SELECT COUNT(*) AS count FROM {table.name} WHERE "
                f"{m.name} >= {q1:.2f} AND {m.name} <= {q3:.2f}",
                "scenario_range", "medium", ("range", "comparison"))
        add(f"Average {_human(m.name)} by {dim} excluding {a}. Top 3.",
            f"SELECT {col.name}, AVG({m.name}) AS average FROM "
            f"{table.name} WHERE {col.name} NOT IN ('{_esc(a)}') "
            f"GROUP BY {col.name} ORDER BY average DESC LIMIT 3",
            "scenario_aggregation", "medium",
            ("avg", "negation", "top"))


def _scenario_candidates(add: _AddFn, catalog: Catalog) -> None:
    """Scenario-matrix families parameterised by ANY catalog: negation
    scope, club/unique grouping, top/bottom ranking, quantifiers,
    comparisons/ranges, corrections, distinct-positive."""
    for table in catalog.tables:
        numeric = _numerics(table)
        for col in _dims(table):
            _scenario_column(add, table, col, numeric)


def generate_candidates(catalog: Catalog,
                        rng: random.Random) -> list[Example]:
    """All template families, parameterised by the catalog alone."""
    ex: list[Example] = []
    add = _make_add(ex)
    for table in catalog.tables:
        if not _IDENT.match(table.name) or not table.columns:
            continue
        _table_counts(add, table)
        _table_aggregates(add, table)
        _table_ranges_bands(add, table)
        _table_time(add, table, rng)
        _cte_candidates(add, table)
    _join_candidates(add, catalog)
    _scenario_candidates(add, catalog)
    _clarify_candidates(add, catalog, ex)
    _paraphrase_candidates(ex)
    # Families can converge on the same question+SQL (range vs scenario);
    # keep first so train/val splits never share a question.
    seen, unique = set(), []
    for cand in ex:
        key = (cand.question.lower(), cand.sql)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


# ---------------------------------------------------------------- intents
WRAPPERS = {
    "sql_only": ["give me SQL for {}", "write a query for {}", "SQL only: {}"],
    "answer": ["{}", "tell me {}", "what is the answer for {}"],
    "chart": ["chart {}", "plot {}", "show a graph of {}"],
    "table": ["show a table of {}", "list {}", "tabulate {}"],
}


def apply_intents(candidates: list[Example], rng: random.Random) -> list[Example]:
    """Expand each candidate into intent variants the shape supports.

    Scalar results -> answer/sql_only. Grouped results -> all four intents.
    Clarify examples stay clarify. This teaches intent routing, not just SQL.
    """
    out: list[Example] = []
    for cand in candidates:
        if cand.intent == "clarify":
            out.append(cand)
            continue
        grouped = bool(re.search(r"GROUP BY|DISTINCT|LIMIT", cand.sql or "", re.I))
        intents = ["answer", "sql_only", "chart", "table"] if grouped \
            else ["answer", "sql_only"]
        for intent in intents:
            wrapper = rng.choice(WRAPPERS[intent])
            question = _q(wrapper.format(cand.question)) \
                if "{}" in wrapper and not wrapper.startswith("{}") else _q(cand.question)
            chart = cand.chart if intent == "chart" else None
            if intent == "chart" and chart is None:
                chart = {"chart_type": "bar", "x": "label", "y": "value",
                         "title": cand.question.title()}
            out.append(Example(question=question, intent=intent, sql=cand.sql,
                               explanation=cand.explanation, family=cand.family,
                               difficulty=cand.difficulty, chart=chart,
                               assumptions=cand.assumptions, tags=cand.tags))
    return out


# ------------------------------------------------------- execution filtering
def execution_filter(examples: list[Example], db_path: str,
                     max_rows: int = 1000) -> tuple[list[Example], dict]:
    """Keep only examples whose SQL runs read-only with sane results."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.set_progress_handler(lambda: 1 if _deadline_hit() else 0, 100_000)
    kept, reasons = [], Counter()
    seen: set[str] = set()
    for ex in examples:
        key = hashlib.sha1(f"{ex.intent}|{ex.question.lower()}|{ex.sql}".encode()).hexdigest()
        if key in seen:
            reasons["duplicate"] += 1
            continue
        seen.add(key)
        if ex.intent == "clarify":
            if ex.sql is not None:
                reasons["clarify_with_sql"] += 1
                continue
            kept.append(ex)
            continue
        try:
            sql = validate_sql(ex.sql or "")
        except ValueError as exc:
            log.debug("guardrail rejected %r: %s", ex.sql, exc)
            reasons["guardrail_reject"] += 1
            continue
        _arm_deadline()
        try:
            rows = conn.execute(sql).fetchmany(max_rows + 1)
        except sqlite3.Error as exc:
            log.debug("execution failed %r: %s", sql, exc)
            reasons["execution_error"] += 1
            continue
        if not rows:
            reasons["empty_result"] += 1
            continue
        if len(rows) > max_rows:
            reasons["too_many_rows"] += 1
            continue
        if all(v is None for row in rows for v in row):
            reasons["all_null"] += 1
            continue
        if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] is None:
            reasons["null_scalar"] += 1
            continue
        if ex.intent == "chart" and (len(rows) < 2 or len(rows[0]) < 2
                                     or not isinstance(rows[0][1], (int, float))):
            reasons["chart_shape"] += 1
            continue
        kept.append(ex)
    conn.close()
    return kept, {"candidates": len(examples), "kept": len(kept),
                  "rejected": dict(reasons)}


_DEADLINE = [0.0]


def _arm_deadline(seconds: float = 2.0) -> None:
    import time
    _DEADLINE[0] = time.monotonic() + seconds


def _deadline_hit() -> bool:
    import time
    return time.monotonic() > _DEADLINE[0]


# ------------------------------------------------------------------- output
def to_sft_row(ex: Example, catalog: Catalog, glossary: list[GlossaryTerm]) -> dict:
    """Chat-format row identical in shape to finetune.export_sft_dataset,
    but with the full INTENT+SCHEMA+QUESTION prompt the chat engine sends."""
    used = [t for t in catalog.tables
            if ex.sql and re.search(rf"\b{t.name}\b", ex.sql, re.I)] or catalog.tables
    prompt = "\n\n".join([f"INTENT: {ex.intent}",
                          "SCHEMA:\n" + retrieval.schema_prompt(used, catalog, glossary),
                          f"QUESTION: {ex.question}"])
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": ex.assistant_json()}],
            "_meta": {"family": ex.family, "difficulty": ex.difficulty,
                      "intent": ex.intent, "tags": ex.tags, "source": "synthetic"}}


def _wrong_variant(sql: str, catalog: Catalog) -> str | None:
    """A plausible wrong SQL for DPO, derived from the SQL + catalog."""
    if "NOT IN" in sql:            # inverted negation (the bug)
        return sql.replace("NOT IN", "IN")
    time_filter = re.search(
        r"\b(\w+) >= '(\d{4}-\d{2}-\d{2})'", sql)
    if time_filter:                # drop the time filter (anti-pattern)
        col = time_filter.group(1)
        wrong = re.sub(rf"\s*AND {col} >= '[^']+'( AND {col} < '[^']+')?",
                       "", sql)
        wrong = re.sub(rf"WHERE {col} >= '[^']+' AND ", "WHERE ", wrong)
        wrong = re.sub(rf"WHERE {col} >= '[^']+'", "", wrong)
        return wrong
    agg = re.search(r"\b(SUM|AVG)\((?:\w+\.)?(\w+)\)", sql)
    if agg:                        # aggregate a key column instead
        table = next((t for t in catalog.tables
                      if t.column(agg.group(2))), None)
        key = next((c for c in table.columns
                    if c.is_primary_key or c.name.endswith("_id")),
                   None) if table else None
        if key is not None and key.name != agg.group(2):
            return sql.replace(agg.group(0),
                               f"{agg.group(1)}({key.name})", 1)
        other = "AVG" if agg.group(1) == "SUM" else "SUM"
        return sql.replace(agg.group(0),
                           f"{other}({agg.group(2)})", 1)
    if "COUNT(DISTINCT" in sql:
        return sql.replace("COUNT(DISTINCT", "COUNT(")
    if "GROUP BY" in sql:          # SELECT * instead of the aggregate
        match = re.search(r"FROM (\w+)", sql)
        if match:
            return "SELECT * FROM " + match.group(1)
    return None


def hard_negative_dpo(examples: list[Example], catalog: Catalog,
                      glossary: list[GlossaryTerm],
                      limit: int = 200) -> list[dict]:
    """Synthetic preference pairs: correct SQL vs a plausible wrong variant."""
    pairs = []
    for ex in examples:
        if not ex.sql or len(pairs) >= limit:
            continue
        wrong = _wrong_variant(ex.sql, catalog)
        if not wrong or wrong == ex.sql:
            continue
        row = to_sft_row(ex, catalog, glossary)
        rejected = Example(ex.question, ex.intent, wrong,
                           ex.explanation, ex.family)
        pairs.append({"prompt": row["messages"][:2],
                      "chosen": [row["messages"][2]],
                      "rejected": [{"role": "assistant",
                                    "content": rejected.assistant_json()}],
                      "_meta": {"source": "synthetic_hard_negative",
                                "family": ex.family}})
    return pairs


def split_dataset(examples: list[Example], seed: int = 42,
                  val_ratio: float = 0.1) -> tuple[list[Example], list[Example]]:
    """Stratified (intent+family) deterministic train/val split."""
    rng = random.Random(seed)
    groups: dict[str, list[Example]] = {}
    for ex in examples:
        groups.setdefault(f"{ex.intent}|{ex.family}", []).append(ex)
    train, val = [], []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda e: e.question)
        rng.shuffle(rows)
        cut = max(1, round(len(rows) * val_ratio)) if len(rows) >= 5 else 0
        val.extend(rows[:cut])
        train.extend(rows[cut:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def dataset_stats(examples: list[Example], rows: list[dict]) -> dict:
    chars = sum(len(json.dumps(r)) for r in rows)
    return {"rows": len(examples), "approx_tokens": chars // 4,
            "by_intent": dict(Counter(e.intent for e in examples)),
            "by_family": dict(Counter(e.family for e in examples)),
            "by_difficulty": dict(Counter(e.difficulty for e in examples)),
            "by_tag": dict(Counter(t for e in examples for t in e.tags)),
            "unique_questions": len({e.question.lower() for e in examples}),
            "unique_sql": len({e.sql for e in examples if e.sql})}


def generate_dataset(db_path: str, out_dir: str = "training/data",
                     seed: int = 42) -> dict:
    """End-to-end: profile -> generate -> intent-expand -> execution-filter
    -> split -> write train/val/DPO JSONL + stats.json. Returns stats."""
    rng = random.Random(seed)
    catalog = build_catalog(db_path)
    glossary = generate_glossary(catalog)
    candidates = apply_intents(generate_candidates(catalog, rng), rng)
    kept, filter_stats = execution_filter(candidates, db_path)
    train, val = split_dataset(kept, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, rows_ex in (("synth_train", train), ("synth_val", val)):
        rows = [to_sft_row(e, catalog, glossary) for e in rows_ex]
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        written[name] = {"path": str(path), **dataset_stats(rows_ex, rows)}
    dpo = hard_negative_dpo(train, catalog, glossary)
    (out / "synth_dpo.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in dpo))
    stats = {"seed": seed, "execution_filter": filter_stats,
             "glossary_terms": len(glossary), "tables": len(catalog.tables),
             "train": written["synth_train"], "val": written["synth_val"],
             "dpo_pairs": len(dpo)}
    (out / "synth_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def generate_multi_domain_dataset(db_paths: dict, out_dir: str = "training/data",
                                  seed: int = 42, per_domain_cap: int = 300) -> dict:
    """Catalog-derived training data across many schemas (v1.10).

    Each domain DB is profiled/generated/execution-filtered independently,
    capped, then merged and shuffled.  No domain vocabulary is baked in;
    schemas come only from the supplied databases.
    """
    rng = random.Random(seed)
    train_rows, val_rows, dpo_rows, per_domain = [], [], [], {}
    for domain in sorted(db_paths):
        db_path = db_paths[domain]
        catalog = build_catalog(db_path)
        glossary = generate_glossary(catalog)
        candidates = apply_intents(generate_candidates(catalog, rng), rng)
        kept, filter_stats = execution_filter(candidates, db_path)
        rng.shuffle(kept)
        kept = kept[:per_domain_cap]
        train, val = split_dataset(kept, seed)
        for ex in train:
            row = to_sft_row(ex, catalog, glossary)
            row["_meta"] = {**row.get("_meta", {}), "domain": domain}
            train_rows.append(row)
        for ex in val:
            row = to_sft_row(ex, catalog, glossary)
            row["_meta"] = {**row.get("_meta", {}), "domain": domain}
            val_rows.append(row)
        for pair in hard_negative_dpo(train, catalog, glossary):
            pair["_meta"] = {**pair.get("_meta", {}), "domain": domain}
            dpo_rows.append(pair)
        per_domain[domain] = {"tables": len(catalog.tables),
                              "kept": len(kept), "train": len(train),
                              "val": len(val), "filter": filter_stats}
    rng.shuffle(train_rows); rng.shuffle(val_rows); rng.shuffle(dpo_rows); dpo_rows = dpo_rows[:400]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("synth_train", train_rows), ("synth_val", val_rows),
                       ("synth_dpo", dpo_rows)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
    stats = {"seed": seed, "multi_domain": True, "domains": per_domain,
             "train_rows": len(train_rows), "val_rows": len(val_rows),
             "dpo_pairs": len(dpo_rows), "per_domain_cap": per_domain_cap}
    (out / "synth_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
