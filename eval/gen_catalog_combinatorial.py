"""Catalog-generated combinatorial eval cases.

Every case is derived from the connected catalog alone -- tables,
columns, profiled distinct values, primary keys and the join graph.
No table or column name from any sample schema appears here, so the
same generator proves (or breaks) the engine on a brand-new database:
table x dimension x filter x measure x wording variants, each with
gold SQL whose rows the answer must match.

Usage in tests/runners:
    from gen_catalog_combinatorial import generate_cases
    cases = generate_cases(catalog)   # [{question, gold_sql, category,
                                      #   expect}]
``expect`` is "rows" (default, scored against gold_sql) or "metadata"
(bare "tables" -- answer must name the tables, no SQL).
"""
import re


def _singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith("uses") and len(word) > 4:
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith(
        ("ss", "us", "is")) and len(word) > 3 else word


def _human(name):
    return name.replace("_", " ")


def _squashed(name):
    return name.replace("_", "")


def _is_numeric(col):
    return any(t in (col.data_type or "").lower() for t in
               ("int", "real", "float", "double", "decimal", "numeric",
                "money"))


def _is_date(col):
    return any(t in (col.data_type or "").lower()
               for t in ("date", "time", "timestamp")) or \
        col.name.endswith(("_ts", "_date", "_at"))


def _pk(table):
    pk = next((c.name for c in table.columns if c.is_primary_key), "")
    if pk:
        return pk
    singular = _singular(table.name)
    return next((c.name for c in table.columns
                 if c.name in (f"{singular}_id", "id")), "")


def _label(table):
    return next((c.name for c in table.columns
                 if "name" in c.name or "title" in c.name), "") or _pk(table)


def _dims(table):
    """Low-cardinality text dimensions from profiling."""
    out = []
    for col in table.columns:
        if col.name.endswith("_id") or "name" in col.name \
                or "email" in col.name or col.pii_tag \
                or _is_numeric(col) or _is_date(col):
            continue
        if col.distinct_values or (col.distinct_count is not None
                                   and 1 < col.distinct_count <= 50):
            out.append(col)
    return out


def _measures(table):
    return [c for c in table.columns
            if _is_numeric(c) and not c.name.endswith("_id")
            and not c.is_primary_key]


def _values(col):
    return [v for v in (col.distinct_values or [])
            if isinstance(v, str) and len(v) > 2]


def _lit(value):
    return "'" + str(value).replace("'", "''") + "'"


def _join_path(catalog, start, goal):
    if start == goal:
        return []
    graph = {}
    for join in catalog.joins or []:
        graph.setdefault(join.left_table, []).append(
            (join.right_table, join.left_column, join.right_column))
        graph.setdefault(join.right_table, []).append(
            (join.left_table, join.right_column, join.left_column))
    queue, seen = [(start, [])], {start}
    while queue:
        node, path = queue.pop(0)
        for nxt, my_col, their_col in graph.get(node, []):
            if nxt in seen:
                continue
            step = path + [(node, my_col, nxt, their_col)]
            if nxt == goal:
                return step
            seen.add(nxt)
            queue.append((nxt, step))
    return None


def _from_clause(catalog, base, target):
    """Gold FROM/JOIN from base to target; (sql, {table: alias}) or None."""
    path = _join_path(catalog, base, target)
    if path is None:
        return None
    aliases = {base: "m"}
    sql = f"{base} m"
    for frm, fcol, to, tcol in path:
        if to in aliases:
            continue
        alias = f"j{len(aliases)}"
        aliases[to] = alias
        sql += f" JOIN {to} {alias} ON {aliases[frm]}.{fcol} = {alias}.{tcol}"
    return sql, aliases


def generate_cases(catalog):
    """All combinatorial cases for a catalog (deduped by question)."""
    cases, seen = [], set()

    def add(category, question, gold_sql="", expect="rows"):
        question = re.sub(r"\s+", " ", question).strip()
        if question.lower() in seen:
            return
        seen.add(question.lower())
        cases.append({"category": category, "question": question,
                      "gold_sql": gold_sql, "expect": expect})

    tables = list(catalog.tables or [])
    # ---- bare nouns -------------------------------------------------
    for q in ("tables", "show tables", "list tables"):
        add("bare_metadata", q, expect="metadata")
    for table in tables:
        t, human, squash = table.name, _human(table.name), _squashed(table.name)
        singular = _human(_singular(table.name))
        count_sql = f"SELECT COUNT(*) AS total FROM {t}"
        for form in {human, squash}:
            add("bare_table", form, count_sql)
        # ---- count wordings -----------------------------------------
        for q in (f"how many {human}", f"count of {human}",
                  f"total {human}", f"number of {squash}",
                  f"how many {squash} are there",
                  f"{human} count please"):
            add("count", q, count_sql)
        if table.row_count == 0:
            for q in (f"how many {human}", f"show {human} by count"):
                add("empty_count", q, count_sql)
        dims, measures = _dims(table), _measures(table)
        # ---- grouped count: table x dimension x wording -------------
        for dim in dims:
            d = _human(dim.name)
            gold = (f"SELECT {dim.name} AS {dim.name}, COUNT(*) AS count "
                    f"FROM {t} GROUP BY {dim.name}")
            for q in (f"{human} by {d}", f"show {squash} by {d}",
                      f"count of {human} per {d}",
                      f"{human} count by {d}",
                      f"how many {human} in each {d}",
                      f"group {human} by {d}"):
                add("grouped_count", q, gold)
            for n in (3, 5):
                add("topn", f"top {n} {d} values in {human} by count",
                    gold + f" ORDER BY count DESC LIMIT {n}")
            add("distinct", f"how many distinct {d} values in {human}",
                f"SELECT COUNT(DISTINCT {dim.name}) AS distinct_count "
                f"FROM {t}")
            add("distinct", f"distinct {d} in {human}",
                f"SELECT DISTINCT {dim.name} AS {dim.name} FROM {t} "
                f"WHERE {dim.name} IS NOT NULL")
            # ---- filter count: table x value x wording --------------
            for value in _values(dim):
                gold_f = (f"SELECT COUNT(*) AS total FROM {t} "
                          f"WHERE {dim.name} = {_lit(value)}")
                for q in (f"how many {human} where {d} is {value}",
                          f"{human} count for {value} {d}",
                          f"how many {human} in {value}"):
                    add("filter_count", q, gold_f)
                add("filter_negated",
                    f"how many {human} where {d} is not {value}",
                    f"SELECT COUNT(*) AS total FROM {t} "
                    f"WHERE {dim.name} <> {_lit(value)}")
                add("filter_negated",
                    f"count {human} excluding {value}",
                    f"SELECT COUNT(*) AS total FROM {t} "
                    f"WHERE {dim.name} NOT IN ({_lit(value)})")
                # two-filter cross: this value x every other dim value
                for other in dims:
                    if other.name == dim.name:
                        continue
                    for ovalue in _values(other):
                        add("filter_two",
                            f"how many {human} where {d} is {value} "
                            f"and {_human(other.name)} is {ovalue}",
                            f"SELECT COUNT(*) AS total FROM {t} WHERE "
                            f"{dim.name} = {_lit(value)} AND "
                            f"{other.name} = {_lit(ovalue)}")
                # grouped + filter cross: dimension x other value
                for other in dims:
                    if other.name == dim.name:
                        continue
                    od = _human(other.name)
                    gold_gf = (
                        f"SELECT {other.name} AS {other.name}, "
                        f"COUNT(*) AS count FROM {t} "
                        f"WHERE {dim.name} = {_lit(value)} "
                        f"GROUP BY {other.name}")
                    for q in (f"{human} by {od} where {d} is {value}",
                              f"{human} in {value} by {od}"):
                        add("grouped_filter", q, gold_gf)
        # ---- measures ------------------------------------------------
        for measure in measures:
            m = _human(measure.name)
            for func, word in (("SUM", "total"), ("AVG", "average"),
                               ("MIN", "minimum"), ("MAX", "maximum")):
                add("measure_agg", f"{word} {m} in {human}",
                    f"SELECT {func}({measure.name}) AS total FROM {t}")
            for dim in dims:
                d = _human(dim.name)
                for func, word in (("SUM", "total"), ("AVG", "average")):
                    gold = (f"SELECT {dim.name} AS {dim.name}, "
                            f"{func}({measure.name}) AS total FROM {t} "
                            f"GROUP BY {dim.name}")
                    for q in (f"{word} {m} by {d} in {human}",
                              f"{word} {m} per {d} for {human}"):
                        add("grouped_measure", q, gold)
                for value in _values(dim):
                    add("measure_filter",
                        f"total {m} in {human} where {d} is {value}",
                        f"SELECT SUM({measure.name}) AS total FROM {t} "
                        f"WHERE {dim.name} = {_lit(value)}")
                    for other in dims:
                        if other.name == dim.name:
                            continue
                        add("grouped_measure_filter",
                            f"total {m} by {_human(other.name)} in "
                            f"{human} where {d} is {value}",
                            f"SELECT {other.name} AS {other.name}, "
                            f"SUM({measure.name}) AS total FROM {t} "
                            f"WHERE {dim.name} = {_lit(value)} "
                            f"GROUP BY {other.name}")
                add("topn_measure",
                    f"top 3 {d} by total {m} in {human}",
                    f"SELECT {dim.name} AS {dim.name}, "
                    f"SUM({measure.name}) AS total FROM {t} "
                    f"GROUP BY {dim.name} ORDER BY total DESC LIMIT 3")
        # ---- time grouping -------------------------------------------
        date_col = next((c for c in table.columns if _is_date(c)), None)
        if date_col is not None:
            gold = (f"SELECT substr(CAST({date_col.name} AS TEXT), 1, 7) "
                    f"AS period, COUNT(*) AS count FROM {t} "
                    f"GROUP BY period")
            for q in (f"{human} by month", f"monthly {human} count",
                      f"count {human} per month"):
                add("time_grouped", q, gold)
        # ---- sample list ----------------------------------------------
        cols = ", ".join(c.name for c in table.columns[:8])
        for q in (f"list {human} sample 5", f"{squash} sample 5"):
            add("sample_list", q, f"SELECT {cols} FROM {t} LIMIT 5")
        # ---- bare entity+id -------------------------------------------
        pk = _pk(table)
        if pk:
            add("entity_id", f"{singular} 1",
                f"SELECT {cols} FROM {t} WHERE {pk} = 1")

    # ---- X by Y (join-path grouping) + entity-id cross counts --------
    for x in tables:
        for y in tables:
            if x.name == y.name:
                continue
            built = _from_clause(catalog, x.name, y.name)
            if built is None:
                continue
            from_sql, aliases = built
            label = _label(y)
            if not label:
                continue
            gold = (f"SELECT {aliases[y.name]}.{label} AS {label}, "
                    f"COUNT(*) AS count FROM {from_sql} "
                    f"GROUP BY {aliases[y.name]}.{label}")
            xh, yh = _human(x.name), _human(y.name)
            for q in (f"show {_squashed(x.name)} by {yh}",
                      f"{xh} per {yh}",
                      f"count of {xh} by {yh}",
                      f"{xh} by {yh} count"):
                add("x_by_y", q, gold)
            for measure in _measures(x):
                gold_m = (f"SELECT {aliases[y.name]}.{label} AS {label}, "
                          f"SUM({aliases[x.name]}.{measure.name}) AS total "
                          f"FROM {from_sql} "
                          f"GROUP BY {aliases[y.name]}.{label}")
                add("x_by_y_measure",
                    f"total {_human(measure.name)} of {xh} by {yh}",
                    gold_m)
            ypk = _pk(y)
            if ypk:
                gold_id = (f"SELECT COUNT(*) AS total FROM {from_sql} "
                           f"WHERE {aliases[y.name]}.{ypk} = 1")
                ys = _human(_singular(y.name))
                for q in (f"check {ys} 1 {_squashed(x.name)} and its count",
                          f"how many {xh} for {ys} 1",
                          f"{ys} id 1 {xh} count"):
                    add("entity_id_cross", q, gold_id)
    # ---- wording-prefix variants of every generated question --------
    base = list(cases)
    for case in base:
        if case["expect"] != "rows":
            continue
        for prefix in ("please ", "show me ", "tell me "):
            if prefix == "show me " and case["category"] == "bare_table":
                continue  # "show me <table>" means list rows, not count
            add(case["category"], prefix + case["question"],
                case["gold_sql"])
    return cases
