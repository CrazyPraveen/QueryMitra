"""Layer 2+10+11: critic/verifier, cost hints, privacy masking.

Deterministic verifier (runs with any model, incl. mock): checks generated
SQL against catalog/glossary/metrics before execution. Issues are fed back
for one correction round; unfixable issues become warnings with explanations.

Slot-validation gate (``validate_slots``): every slot the understanding
layer parsed — entity/measure/dimension tables (joins), measure aggregate,
grouping, filters, limit, sort, granularity, time range — must be present
in the generated SQL, otherwise the caller clarifies instead of running a
confident-wrong query. Slots are read generically from the understanding
object/dict (plus optional planner ``expected`` overrides for follow-up
transforms); nothing here is keyed to a table, column or question wording.
"""
import re

from ocientai.services.pipeline import PII_PATTERNS

SELECT_STAR = re.compile(r"SELECT\s+(DISTINCT\s+)?\*", re.I)
AGG = re.compile(r"\b(SUM|COUNT|AVG|MIN|MAX)\s*\(", re.I)

_AGG_FOR_OP = {"sum": "SUM", "total": "SUM", "avg": "AVG", "average": "AVG",
               "mean": "AVG", "min": "MIN", "minimum": "MIN",
               "max": "MAX", "maximum": "MAX", "count": "COUNT"}


# --------------------------------------------------------------------------
# slot-validation gate
# --------------------------------------------------------------------------
def _as_dict(understanding) -> dict:
    if understanding is None:
        return {}
    if isinstance(understanding, dict):
        return dict(understanding)
    if hasattr(understanding, "to_dict"):
        try:
            return dict(understanding.to_dict())
        except Exception:
            pass
    return {k: getattr(understanding, k) for k in (
        "operation", "entity_table", "measure_table", "measure_column",
        "dimension_table", "dimension_column", "filters", "time_range",
        "granularity", "sort", "limit", "sample_limit", "distinct_tables",
        "distinct_columns", "distinct_mode", "detail", "chart")
        if hasattr(understanding, k)}


def _detail_values(detail, keys):
    """Recursively collect values for any of ``keys`` in a detail dict."""
    found = []
    if isinstance(detail, dict):
        for key, value in detail.items():
            if key in keys and value not in (None, "", [], {}):
                found.append(value)
            found.extend(_detail_values(value, keys))
    elif isinstance(detail, (list, tuple)):
        for item in detail:
            found.extend(_detail_values(item, keys))
    return found


def _bare(value) -> str:
    """Last bare part of a possibly qualified/quoted identifier.

    ``test.customers`` / `` `test`.`customers` `` / ``customers.city``
    address the catalog refs ``customers`` / ``city``; qualifiers are
    addressing, not different tables/columns."""
    if not isinstance(value, str):
        return ""
    parts = [p.strip().strip('"`[]') for p in value.strip().split(".")]
    parts = [p for p in parts if p]
    return parts[-1] if parts else ""


def _norm_filters(raw) -> list[dict]:
    out = []
    for f in raw or []:
        if not isinstance(f, dict):
            continue
        column = _bare(f.get("column") or f.get("col") or "")
        if not column:
            continue
        out.append({"table": _bare(f.get("table", "")), "column": column,
                    "op": str(f.get("op") or f.get("operator") or "=").lower(),
                    "value": f.get("value", f.get("values"))})
    return out


def _norm_measures(slots: dict, expected: dict) -> list[dict]:
    measures = []
    op = str(slots.get("operation") or "").lower()
    agg = _AGG_FOR_OP.get(op)
    _mc_refs = [r.strip() for r in str(slots.get("measure_column") or "").split(",") if r.strip()]
    measure_column = _bare(_mc_refs[0]) if _mc_refs else ""
    for _ref in _mc_refs[1:]:
        slots.setdefault("detail", {}).setdefault("measures", []).append(
            {"agg": op or "sum", "column": _bare(_ref),
             "table": slots.get("measure_table", "")}) if isinstance(slots.get("detail"), dict) else None
    if agg == "COUNT" and measure_column in ("*", "1"):
        # declared COUNT(*) / COUNT(1): row-count slot, no column
        measure_column = ""
    if agg and measure_column:
        measures.append({"agg": agg, "column": measure_column,
                         "table": _bare(slots.get("measure_table", ""))})
    elif agg == "COUNT":
        measures.append({"agg": "COUNT", "column": "",
                         "table": _bare(slots.get("entity_table", ""))})
    # extra measures declared in detail / expected (multi-measure,
    # follow-up "add <measure>"): [{agg|operation, column, table}]
    extra = []
    for src in (expected.get("measures"), slots.get("measures")):
        if isinstance(src, list):
            extra.extend(src)
    for item in _detail_values(slots.get("detail") or {}, {"measures"}):
        if isinstance(item, list):
            extra.extend(item)
    for m in extra:
        if isinstance(m, dict) and (m.get("column") or m.get("measure_column")):
            m_agg = _AGG_FOR_OP.get(
                str(m.get("agg") or m.get("operation") or "sum").lower(),
                str(m.get("agg") or "SUM").upper())
            entry = {"agg": m_agg,
                     "column": _bare(m.get("column")
                                     or m.get("measure_column") or ""),
                     "table": _bare(m.get("table")
                                    or m.get("measure_table", ""))}
            if entry["agg"] == "COUNT" and entry["column"] in ("*", "1"):
                entry["column"] = ""
            if entry not in measures:
                measures.append(entry)
    return measures


def _clause(sql_low: str, keyword: str, terminators) -> str:
    """Text after a top-level-ish keyword up to the next terminator."""
    m = re.search(r"\b" + keyword + r"\b", sql_low)
    if not m:
        return ""
    rest = sql_low[m.end():]
    cut = len(rest)
    for term in terminators:
        tm = re.search(r"\b" + term + r"\b", rest)
        if tm:
            cut = min(cut, tm.start())
    return rest[:cut]


def _value_present(sql_low: str, value) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_value_present(sql_low, v) for v in value)
    text = str(value).strip().lower()
    if not text:
        return True
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        # numeric literal, tolerating 1 vs 1.0
        num = float(text)
        return any(abs(float(n) - num) < 1e-9
                   for n in re.findall(r"-?\d+(?:\.\d+)?", sql_low))
    escaped = text.replace("'", "''")
    return (f"'{escaped}'" in sql_low or f'"{escaped}"' in sql_low
            or bool(re.search(r"\b" + re.escape(text) + r"\b", sql_low)))


def _filter_present(sql_low: str, filt: dict) -> bool:
    column = filt["column"].lower()
    op, value = filt["op"], filt["value"]
    col_ref = r"(?:\w+\.)?" + re.escape(column) + r"\b"
    if op in ("is_null", "is null", "null"):
        return bool(re.search(col_ref + r"\s+is\s+null", sql_low))
    if op in ("is_not_null", "is not null", "not_null"):
        return bool(re.search(col_ref + r"\s+is\s+not\s+null", sql_low))
    if op in ("year_eq", "year"):
        return _value_present(sql_low, value) and bool(re.search(col_ref, sql_low))
    if op in ("month_eq", "month"):
        # month-of-date filter in any dialect spelling
        try:
            month = int(value)
        except (TypeError, ValueError):
            return False
        patterns = [
            r"month\s*\(\s*(?:\w+\.)?" + re.escape(column) + r"\b[^)]*\)\s*=\s*"
            + str(month) + r"\b",
            r"extract\s*\(\s*month\s+from\s+(?:\w+\.)?"
            + re.escape(column) + r"\b[^)]*\)\s*=\s*" + str(month) + r"\b",
            r"substr\s*\(.+?" + re.escape(column)
            + r".+?,\s*6\s*,\s*2\s*\)\s*=\s*'0?" + str(month) + r"'",
            r"strftime\s*\(\s*'%m'\s*,\s*(?:\w+\.)?"
            + re.escape(column) + r"\b[^)]*\)\s*=\s*'0?" + str(month) + r"'",
            r"date_format\s*\([^)]*" + re.escape(column)
            + r"[^)]*'%m'[^)]*\)\s*=\s*'0?" + str(month) + r"'",
        ]
        return any(re.search(p, sql_low) for p in patterns)
    if not re.search(col_ref, sql_low):
        return False
    # comparison direction must match for ordered ops
    sql_op = {"==": "=", "eq": "=", "ne": "!=", "neq": "!=", "gt": ">",
              "lt": "<", "gte": ">=", "lte": "<=", "ge": ">=",
              "le": "<="}.get(op, op)
    if sql_op in (">", "<", ">=", "<="):
        # column <op> value, or value <flipped-op> column, or a
        # wrapped column expression (substr(col,...) >= '...') nearby
        flipped = {">": "<", "<": ">", ">=": "<=", "<=": ">="}[sql_op]
        neighbour = {">": ">=", "<": "<=", ">=": ">", "<=": "<"}[sql_op]
        near = re.search(col_ref + r"[^,)]{0,40}?(?:"
                         + re.escape(sql_op) + r"(?![=>])|"
                         + re.escape(neighbour) + r")", sql_low)
        wrapped = re.search(r"\b\w+\s*\(.+?" + col_ref
                            + r".+?\)\s*" + re.escape(sql_op), sql_low)
        if not (near or wrapped):
            # value-first form: 5 < column
            if re.search(re.escape(flipped) + r"\s*" + col_ref, sql_low):
                return _value_present(sql_low, value)
            # bucket CASE: the last bucket is often the ELSE branch,
            # with the boundary only in its label
            return "case when" in sql_low and bool(
                re.search(col_ref, sql_low)) and \
                _value_present(sql_low, value)
        return _value_present(sql_low, value)
    if sql_op in ("in", "not_in", "not in"):
        neg = "not" in sql_op
        if neg and "left join" in sql_low and re.search(
                col_ref + r"\s*=\s*'", sql_low) and \
                _value_present(sql_low, value):
            # conditional LEFT JOIN ... ON status='completed' keeps
            # rows with no match: the "including those with none" shape
            return True
        m = re.search(col_ref + r"\s+(not\s+)?in\s*\(", sql_low)
        if not m or bool(m.group(1)) != neg:
            # an IN list may also be spelled as OR-ed equalities
            return _value_present(sql_low, value) and bool(
                re.search(col_ref + r"\s*=", sql_low)) and not neg
        return _value_present(sql_low, value)
    if sql_op == "like":
        return bool(re.search(col_ref + r"\s+(not\s+)?like\b", sql_low)) \
            and _value_present(sql_low, value)
    if sql_op in ("!=", "<>"):
        return bool(re.search(col_ref + r"\s*(!=|<>)", sql_low)) \
            and _value_present(sql_low, value)
    if sql_op == "between":
        return bool(re.search(col_ref + r"\s+between\b", sql_low)) \
            and _value_present(sql_low, value)
    # equality (default): column = value, allowing wrapped column
    # expressions such as substr(CAST(col AS TEXT),1,4) = '2023'
    if re.search(col_ref + r"\s*=", sql_low) \
            or re.search(r"\b\w+\s*\(.+?" + col_ref + r".+?\)\s*=",
                         sql_low):
        return _value_present(sql_low, value)
    return False


_GRANULARITY_PATTERNS = {
    "month": [r"date_trunc\s*\(\s*'month'", r"trunc\s*\([^)]*'month'",
              r"substr\s*\(.+?,\s*1\s*,\s*7\s*\)",
              r"strftime\s*\(\s*'%y-%m'", r"date_format\s*\([^)]*'%y-%m'",
              r"extract\s*\(\s*month\b", r"\bmonth\s*\(",
              r"group by[^;]*\bmonth\b"],
    "week": [r"date_trunc\s*\(\s*'week'", r"trunc\s*\([^)]*'week'",
             r"strftime\s*\(\s*'%y-%[wu]'", r"date_format\s*\([^)]*'%y-%u'",
             r"extract\s*\(\s*week\b", r"\bweek\s*\(",
             r"date\s*\([^)]*'weekday", r"group by[^;]*\bweek\b"],
    "day": [r"date_trunc\s*\(\s*'day'", r"substr\s*\(.+?,\s*1\s*,\s*10\s*\)",
            r"cast\s*\([^)]*as\s+date\s*\)", r"strftime\s*\(\s*'%y-%m-%d'",
            r"date_format\s*\([^)]*'%y-%m-%d'", r"\bdate\s*\(\s*(?:\w+\.)?\w+\s*\)",
            r"group by[^;]*\b(day|date)\b"],
    "year": [r"date_trunc\s*\(\s*'year'", r"substr\s*\(.+?,\s*1\s*,\s*4\s*\)",
             r"strftime\s*\(\s*'%y'", r"extract\s*\(\s*year\b",
             r"\byear\s*\(", r"group by[^;]*\byear\b"],
    "quarter": [r"date_trunc\s*\(\s*'quarter'", r"extract\s*\(\s*quarter\b",
                r"\bquarter\s*\(", r"-q'", r"group by[^;]*\bquarter\b"],
    "hour": [r"date_trunc\s*\(\s*'hour'", r"extract\s*\(\s*hour\b",
             r"\bhour\s*\(", r"strftime\s*\(\s*'%h'",
             r"date_format\s*\([^)]*'%y-%m-%d %h'",
             r"group by[^;]*\bhour\b"],
}


def validate_slots(sql: str, understanding=None, catalog=None,
                   expected: dict | None = None) -> dict:
    """Check every understood slot is present in ``sql``.

    ``expected`` (planner follow-up transform slots) overrides
    sort/limit/granularity and adds/replaces filters and measures, so a
    transform the question parser cannot re-derive (sort ascending after
    "top 5", only-January, add-measure) is still gated.
    Returns {"ok", "issues", "missing"} — missing names the slot class.
    """
    expected = expected or {}
    slots = _as_dict(understanding)
    # declared refs may be schema/table-qualified (test.customers,
    # customers.city) or COUNT(*) spelled measure_column="*"
    for key in ("entity_table", "measure_table", "dimension_table",
                "measure_column", "dimension_column"):
        if slots.get(key):
            slots[key] = _bare(str(slots[key]))
    issues: list[str] = []
    missing: list[str] = []

    def fail(kind: str, message: str):
        if kind not in missing:
            missing.append(kind)
        issues.append(message)

    if not sql:
        return {"ok": False, "issues": ["no SQL generated"],
                "missing": ["sql"]}
    low = re.sub(r"\s+", " ", sql.lower())
    known_tables = {t.name.lower() for t in catalog.tables} if catalog else None

    # --- tables / joins -------------------------------------------------
    filters = _norm_filters(slots.get("filters"))
    for f in _norm_filters(expected.get("filters")):
        filters = [x for x in filters if x["column"] != f["column"]] + [f]
    signals = [str(x) for x in slots.get("signals") or []]
    typo_targets = {sig.split("->")[-1] for sig in signals
                    if sig.startswith("typo:") and "->" in sig}
    approx_measure = bool(slots.get("measure_column")) and any(
        sig.startswith("measure~") and slots["measure_column"] in sig
        for sig in signals) and not any(
        sig == f"measure:{slots.get('measure_table', '')}."
               f"{slots.get('measure_column', '')}" for sig in signals)
    operation = str(slots.get("operation") or "").lower()
    required_tables = set()
    for key in ("entity_table", "measure_table", "dimension_table"):
        if key == "measure_table" and approx_measure:
            continue
        if operation == "complex" and key in ("entity_table",
                                              "measure_table"):
            # complex shapes are composer-owned; partial parser slots
            # for entity/measure are not hard requirements there
            continue
        if slots.get(key):
            required_tables.add(_bare(str(slots[key])).lower())
    required_tables.update(_bare(str(t)).lower()
                           for t in slots.get("distinct_tables") or [])
    required_tables.update(f["table"].lower() for f in filters if f["table"])
    for value in _detail_values(slots.get("detail") or {},
                                {"join_tables", "join_table", "tables",
                                 "second_table", "related_table"}):
        if isinstance(value, str):
            required_tables.add(_bare(value).lower())
        elif isinstance(value, (list, tuple)):
            required_tables.update(_bare(str(v)).lower() for v in value)
    required_tables.update(_bare(str(t)).lower()
                           for t in expected.get("tables") or [])
    if known_tables is not None:
        required_tables &= known_tables
    # schema-qualified FROM/JOIN (test.customers, `test`.`customers`)
    # addresses the catalog table customers
    used_tables = {m.lower() for m in re.findall(
        r'\b(?:from|join)\s+(?:[\w"`\[\]]+\s*\.\s*)?'
        r'["`\[]?(\w+)', low)}
    # entity represented through its key in another table (distinct
    # customers counted via orders.customer_id), or as a noun modifier
    # of a measure resolved to a different table (order amount ->
    # order_items.line_amount), needs no direct FROM/JOIN
    entity = _bare(str(slots.get("entity_table") or "")).lower()
    if entity and entity in required_tables and catalog:
        entity_table = next((t for t in catalog.tables
                             if t.name.lower() == entity), None)
        pk_cols = [c.name.lower() for c in entity_table.columns
                   if c.is_primary_key] if entity_table else []
        measure_table = _bare(str(slots.get("measure_table")
                                  or "")).lower()
        if any(re.search(r"\b" + re.escape(pk) + r"\b", low)
               for pk in pk_cols) or (
                measure_table and measure_table != entity
                and measure_table in used_tables):
            required_tables.discard(entity)
    for table in sorted(required_tables - used_tables):
        fail("join" if len(required_tables) > 1 else "table",
             f"understood table '{table}' is not in the SQL "
             f"(missing join/from)")
    if len(required_tables) > 1 and not required_tables <= used_tables \
            and not re.search(r"\bjoin\b", low) \
            and not re.search(r"\bfrom\s+\w+\s*,\s*\w+", low):
        # all required tables present via subquery/CTE also satisfies
        # the join slot (e.g. NOT EXISTS anti-join)
        fail("join", "question spans multiple tables but SQL has no JOIN")

    # --- measure aggregate ---------------------------------------------
    measures = _norm_measures(slots, expected)
    if operation == "complex":
        measures = [m for m in measures
                    if m in _norm_measures({}, expected)]
    if typo_targets and slots.get("measure_column"):
        # e.g. "prime" typo-matched to "price": not a hard measure slot
        measures = [m for m in measures
                    if not any(t in m["column"] for t in typo_targets)
                    or m in _norm_measures({}, expected)]
    if approx_measure:
        measures = [m for m in measures
                    if m["column"] != slots.get("measure_column")
                    or m in _norm_measures({}, expected)]
    detail = slots.get("detail") or {}
    list_rows = bool(detail.get("list_rows")) if isinstance(detail, dict) else False
    for measure in measures:
        agg, column = measure["agg"], measure["column"]
        if column and agg.upper() in ("MEDIAN", "RATIO", "RATIO_PCT",
                                      "PCT_CONDITION", "AVG_WHEN",
                                      "AVG_WHEN_NOT", "GROWTH", "SHARE"):
            # analytic measure shapes: median via ROW_NUMBER ordering,
            # ratio/share via division, conditional avg/pct via CASE.
            # The numerator/condition column must appear in that shape;
            # a bare SUM(column) does not satisfy it.
            col = re.escape(column.lower())
            shape_ok = {
                "MEDIAN": bool(re.search(
                    r"\bmedian\s*\([^)]*\b" + col + r"\b", low)
                    or (re.search(r"row_number\s*\(\s*\)\s*over\s*"
                                  r"\(\s*order by[^)]*\b" + col + r"\b",
                                  low)
                        and re.search(r"\b" + col + r"\b", low))),
                "RATIO": bool(re.search(r"\b" + col + r"\b[^;]*/", low)
                              or re.search(r"/[^;]*\b" + col + r"\b", low)),
                "RATIO_PCT": bool(re.search(
                    r"100(?:\.0)?\s*\*[^;]*\b" + col + r"\b[^;]*/",
                    low)),
                "PCT_CONDITION": bool(re.search(
                    r"100(?:\.0)?\s*\*\s*sum\s*\(\s*case when", low)),
                "AVG_WHEN": bool(re.search(
                    r"\bavg\s*\(\s*case when.{0,80}?\b" + col + r"\b",
                    low)),
                "AVG_WHEN_NOT": bool(re.search(
                    r"\bavg\s*\(\s*case when\s+not\b.{0,80}?\b"
                    + col + r"\b", low)),
                "GROWTH": bool(re.search(r"\b" + col + r"\b", low)
                               and "/" in low),
                "SHARE": bool(re.search(r"\b" + col + r"\b", low)
                              and "/" in low),
            }[agg.upper()]
            if not shape_ok:
                fail("measure",
                     f"understood measure {agg}({column}) is not in "
                     f"the SQL")
            continue
        if column and list_rows and agg.upper() in ("MAX", "MIN"):
            # top/longest rows: ORDER BY <measure> DESC/ASC LIMIT n is
            # the max/min slot, not a MAX() aggregate
            direction = "desc" if agg.upper() == "MAX" else "asc"
            if not re.search(r"order by[^;]*\b"
                             + re.escape(column.lower())
                             + r"\b[^;]*\b" + direction + r"\b", low):
                fail("measure",
                     f"understood measure {agg}({column}) is not in "
                     f"the SQL")
            continue
        if column:
            # aggregate of an expression containing the column counts
            # (SUM(quantity * unit_price) is a unit_price measure)
            if agg.upper() in ("DISTINCT_COUNT", "COUNT_DISTINCT"):
                pattern = (r"\bcount\s*\(\s*distinct\s+"
                           r"(?:\w+\.)?" + re.escape(column.lower())
                           + r"\b")
            else:
                pattern = (r"\b" + agg.lower()
                           + r"\s*\(\s*(?:distinct\s+)?"
                           r"[^()]*\b" + re.escape(column.lower())
                           + r"\b")
            # COUNT(<column>) and COUNT(*) / COUNT(1) are the same
            # row-count slot; COUNT(DISTINCT ...) is not
            count_star = agg.upper() == "COUNT" and re.search(
                r"\bcount\s*\(\s*(?:\*|1)\s*\)", low)
            if not count_star and not re.search(pattern, low):
                fail("measure",
                     f"understood measure {agg}({column}) is not in the SQL")
        elif not re.search(r"\bcount\s*\(", low):
            fail("measure", "understood count is not in the SQL")

    # --- distinct --------------------------------------------------------
    distinct_cols = [_bare(d.get("column") or "") for d in
                     slots.get("distinct_columns") or []
                     if isinstance(d, dict) and d.get("column")]
    if slots.get("distinct_mode") or distinct_cols:
        if "distinct" not in low:
            fail("distinct", "understood distinct is not in the SQL")
        for column in distinct_cols:
            if not re.search(r"\b" + re.escape(column.lower()) + r"\b", low):
                fail("distinct",
                     f"distinct column '{column}' is not in the SQL")

    # --- grouping --------------------------------------------------------
    group_cols = []
    if slots.get("dimension_column"):
        group_cols.extend(_bare(r) for r in str(slots["dimension_column"]).split(",") if r.strip())
    for value in _detail_values(slots.get("detail") or {},
                                {"dimension_columns", "group_columns",
                                 "second_dimension_column"}):
        if isinstance(value, str):
            group_cols.append(_bare(value))
        elif isinstance(value, (list, tuple)):
            group_cols.extend(_bare(str(v)) for v in value)
    if expected.get("group_columns"):
        # an explicit dimension-switch transform replaces the grouping
        group_cols = [_bare(str(c)) for c in expected["group_columns"]]
    else:
        group_cols.extend(_bare(str(c))
                          for c in expected.get("group_columns") or [])
    granularity = expected.get("granularity") or slots.get("granularity")
    group_clause = _clause(low, r"group\s+by",
                           (r"having", r"order\s+by", r"limit"))
    # SELECT alias -> defining expression (DATE_FORMAT(ts) AS month,
    # CASE ... fare_amount ... END AS fare_bucket)
    alias_expr = {}
    for m in re.finditer(r"(.+?)\bas\s+[`\"\[]?(\w+)", low):
        alias_expr[m.group(2)] = m.group(1)
    filtered_cols = {f["column"].lower() for f in filters}
    for column in dict.fromkeys(group_cols):
        if column.lower() in filtered_cols and not group_clause:
            continue  # grouping by a single filtered value is redundant
        if not group_clause:
            fail("group",
                 f"understood grouping by '{column}' but SQL has no "
                 f"GROUP BY")
        elif not re.search(r"\b" + re.escape(column.lower()) + r"\b",
                           group_clause):
            # grouping by the joined name/label of an id dimension
            # (product_id -> product_name) is the same grouping
            stem = column.lower()[:-3] if column.lower().endswith("_id") \
                else ""
            label_grouped = stem and re.search(
                r"\b" + re.escape(stem) + r"_(name|label|title)\b",
                group_clause) and re.search(
                r"\bjoin\b[^;]*\b" + re.escape(column.lower()) + r"\b",
                low)
            alias_grouped = any(
                re.search(r"\b" + re.escape(a) + r"\b", group_clause)
                and re.search(r"\b" + re.escape(column.lower()) + r"\b", expr)
                for a, expr in alias_expr.items())
            if not label_grouped and not alias_grouped:
                fail("group",
                     f"understood grouping by '{column}' is not in the "
                     f"SQL GROUP BY")

    # --- filters ---------------------------------------------------------
    filters = [f for f in filters
               if str(f["value"]).lower() not in typo_targets]
    for filt in filters:
        if not _filter_present(low, filt):
            fail("filter",
                 f"understood filter {filt['column']} {filt['op']} "
                 f"{filt['value']!r} is not in the SQL")

    # --- granularity / time ---------------------------------------------
    if granularity:
        patterns = _GRANULARITY_PATTERNS.get(str(granularity).lower(), [])
        if patterns and not any(re.search(p, low) for p in patterns):
            fail("granularity",
                 f"understood {granularity} granularity is not in the SQL")
    time_range = expected.get("time_range") or slots.get("time_range") or {}
    if isinstance(time_range, dict) and time_range:
        kind = time_range.get("kind")
        if kind == "year" and time_range.get("year") is not None \
                and not _value_present(low, time_range["year"]):
            fail("time_filter",
                 f"understood year {time_range['year']} filter is not "
                 f"in the SQL")
        elif kind == "month" and time_range.get("month") is not None:
            column = time_range.get("column") or ""
            probe = {"column": column, "op": "month_eq",
                     "value": time_range["month"]}
            if not column or not _filter_present(low, probe):
                fail("time_filter",
                     f"understood month {time_range['month']} filter is "
                     f"not in the SQL")
        elif kind == "last" and not re.search(
                r"\b(date|current_date|now|interval|dateadd|date_add)\b",
                low):
            fail("time_filter",
                 "understood relative time filter is not in the SQL")

    # --- limit -----------------------------------------------------------
    limit = expected.get("limit", slots.get("limit"))
    if limit is None:
        limit = slots.get("sample_limit")
    if limit is not None and operation != "histogram":
        found = [int(n) for n in re.findall(r"\blimit\s+(\d+)", low)]
        found += [int(n) for n in re.findall(r"\btop\s+(\d+)\b", low)]
        found += [int(n) for n in
                  re.findall(r"fetch\s+first\s+(\d+)", low)]
        if int(limit) not in found:
            fail("limit",
                 f"understood limit {limit} is not in the SQL "
                 f"(found {found or 'none'})")

    # --- sort ------------------------------------------------------------
    sort = expected.get("sort") or slots.get("sort")
    if isinstance(slots.get("detail"), dict) and slots["detail"].get("sort_advisory") and not expected.get("sort"):
        sort = ""
    if sort in ("asc", "desc"):
        # last ORDER BY wins: a wrapped top-N re-sort has an inner
        # selection order and an outer display order
        _orders = list(re.finditer(r"\border\s+by\b", low))
        order_clause = low[_orders[-1].end():] if _orders else ""
        order_clause = re.split(r"\blimit\b", order_clause)[0]
        if not order_clause:
            fail("sort", f"understood sort {sort} but SQL has no ORDER BY")
        elif sort == "desc" and not re.search(r"\bdesc\b", order_clause):
            fail("sort", "understood sort desc is not in the SQL ORDER BY")
        elif sort == "asc":
            first_key = order_clause.split(",")[0]
            if re.search(r"\bdesc\b", first_key):
                fail("sort",
                     "understood sort asc but SQL ORDER BY is DESC")

    # --- having / ratio shapes declared in detail -----------------------
    detail = slots.get("detail") or {}
    if _detail_values(detail, {"having", "having_threshold",
                               "min_count", "threshold_count"}) \
            and "having" not in low:
        fail("having", "understood HAVING threshold is not in the SQL")
    # conditional-percentage measure declared in detail (empty column)
    for item in _detail_values(detail, {"measures"}):
        if isinstance(item, list):
            for m in item:
                if isinstance(m, dict) and str(
                        m.get("agg") or "").lower() == "pct_condition" \
                        and not re.search(
                            r"100(?:\.0)?\s*\*\s*sum\s*\(\s*case when",
                            low):
                    fail("measure",
                         "understood percentage-of-condition measure "
                         "is not in the SQL")
    op = str(slots.get("operation") or "").lower()
    if op in ("share", "percentage", "percent", "ratio"):
        # a per-entity ratio is often composed as nested AVG, no literal /
        if "/" not in low and "100" not in low and "avg(" not in low:
            fail("ratio", "understood ratio/percentage is not in the SQL")

    return {"ok": not issues, "issues": issues, "missing": missing}


def verify_sql(sql: str, question: str, catalog, metrics=None,
               understanding=None, expected: dict | None = None) -> dict:
    issues, warnings = [], []
    if not sql:
        return {"ok": False, "issues": ["no SQL generated"], "warnings": []}
    lowered = sql.lower()
    known_tables = {t.name.lower() for t in catalog.tables} if catalog else set()
    used = {m.lower() for m in re.findall(
        r'\b(?:FROM|JOIN)\s+(?:[\w"`\[\]]+\s*\.\s*)?'
        r'["`\[]?(\w+)', sql, re.I)}
    unknown = used - known_tables - {"select"}
    # CTE names are defined in WITH ... AS — exclude them
    ctes = {m.lower() for m in re.findall(r"(?:WITH|,)\s+(\w+)\s+AS\s*\(", sql, re.I)}
    unknown -= ctes
    if unknown:
        issues.append(f"unknown table(s): {', '.join(sorted(unknown))}")
    if SELECT_STAR.search(sql):
        warnings.append("SELECT * — project only needed columns (cost/privacy).")
    joins = len(re.findall(r"\bJOIN\b", sql, re.I))
    if joins and AGG.search(sql) and "group by" not in lowered:
        warnings.append("aggregate over a JOIN without GROUP BY — check fan-out double counting.")
    if joins >= 2 and "group by" in lowered and not re.search(r"\bWITH\b", sql, re.I):
        warnings.append("multi-join aggregation — consider aggregating in a CTE before joining.")
    q = question.lower()
    if re.search(r"\bby \w+", q) and "group by" not in lowered and AGG.search(sql):
        issues.append("question asks 'by <dimension>' but SQL has no GROUP BY")
    # slot-validation gate: understood slots must all be in the SQL
    if understanding is not None or expected:
        gate = validate_slots(sql, understanding, catalog, expected)
        for issue in gate["issues"]:
            if issue not in issues:
                issues.append(issue)
    for metric in metrics or []:
        agg = metric["expression"].split("(")[0]
        col = metric["expression"].split(".")[-1].rstrip(")")
        if agg.lower() not in lowered or (col.lower() not in lowered
                and not (agg == "COUNT" and "count(*)" in lowered)):
            warnings.append(
                f"metric '{metric['name']}' should reuse {metric['expression']}")
    if catalog and catalog.adapter == "ocient":
        for table in catalog.tables:
            keys = ([table.time_key] if table.time_key else []) + list(table.clustering_key)
            if table.name.lower() in lowered and keys and \
                    not any(k.lower() in lowered for k in keys):
                warnings.append(
                    f"cost: {table.name} queried without TimeKey/Clustering "
                    f"filter ({', '.join(keys)}) — may scan many segments.")
    return {"ok": not issues, "issues": issues, "warnings": warnings}


def explain_block(reason: str) -> str:
    return (f"Blocked by guardrails: {reason}. OcientAI only runs read-only "
            "SELECT/WITH queries within row/time limits; rephrase as a "
            "read-only question or ask an admin to run it directly.")


def mask_rows(columns: list[str], rows: list, role: str = "owner",
              catalog=None) -> tuple[list, list[str]]:
    """Mask PII columns for restricted roles only (analyst/viewer/...).

    Owner/admin (the default) see their own data unmasked.
    Returns (rows, masked_columns)."""
    if role in ("admin", "owner") or not rows:
        return rows, []
    pii_cols = {}
    if catalog:
        for table in catalog.tables:
            for col in table.columns:
                if col.pii_tag:
                    pii_cols[col.name.lower()] = col.pii_tag
    masked_idx = []
    for i, col in enumerate(columns):
        tag = pii_cols.get(col.lower()) or next(
            (t for t, p in PII_PATTERNS.items() if p.search(col)), "")
        if tag:
            masked_idx.append((i, col))
    if not masked_idx:
        return rows, []
    out = []
    for row in rows:
        row = list(row)
        for i, _col in masked_idx:
            v = str(row[i]) if row[i] is not None else ""
            row[i] = (v[:1] + "***" + v[-4:]) if "@" in v and len(v) > 5 else "***"
        out.append(row)
    return out, [c for _i, c in masked_idx]
