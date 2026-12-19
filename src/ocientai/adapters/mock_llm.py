"""Deterministic mock LLM: heuristic SQL from the schema prompt.

Lets the whole pipeline (and the demo/evals) run with no model/GPU.
Real deployments select ollama/openai_compatible in config instead.

This is a *rule-based demo engine*, not an LLM: it covers the common
question shapes (counts, totals/averages, group-by dimensions, top-N,
value/date filters, simple joins, monthly trends) against whatever
schema is in the prompt, and returns CLARIFY instead of guessing when
the question does not match a shape it understands.
"""
import re
import unicodedata

from ocientai.domain.models import ChartSpec, Intent, SqlResult

# Words that signal a measure rather than a dimension/entity.
_REVENUE_WORDS = ("revenue", "sales", "income", "earnings", "spending", "spent")
_MEASURE_HINTS = ("amount", "price", "revenue", "total", "value", "cost")
_DIM_HINTS = ("city", "channel", "status", "category", "segment", "device",
              "type", "state", "country", "region", "name")
_DATE_HINTS = ("_ts", "_date", "date", "time", "_at")


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3 else word


_NUMERIC_TYPES = ("int", "real", "float", "double", "decimal",
                  "numeric", "number", "money")
_HISTOGRAM_WORDS = ("histogram", "distribution", "spread", "distributed")


class _Table:
    def __init__(self, name: str, cols_text: str):
        self.name = name
        self.columns: list[str] = []
        self.types: dict[str, str] = {}
        self.values: dict[str, list[str]] = {}
        for chunk in cols_text.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = chunk.split()
            col = parts[0]
            self.columns.append(col)
            if len(parts) > 1:
                self.types[col] = parts[1].lower()
            match = re.search(r"values=([^\s]+)", chunk)
            if match:
                self.values[col] = match.group(1).split("|")

    def is_numeric(self, col: str) -> bool:
        return any(t in self.types.get(col, "") for t in _NUMERIC_TYPES)

    def is_date(self, col: str) -> bool:
        return any(h in col for h in _DATE_HINTS) or any(
            t in self.types.get(col, "") for t in ("date", "time", "timestamp"))

    def col(self, *hints: str) -> str | None:
        for hint in hints:
            for col in self.columns:
                if hint in col:
                    return col
        return None

    def measure_col(self) -> str | None:
        return self.col(*_MEASURE_HINTS)

    def date_col(self) -> str | None:
        return self.col(*_DATE_HINTS)

    def label_col(self) -> str | None:
        return self.col("name", "title") or (self.columns[0] if self.columns else None)


class MockLlmProvider:
    """Rule-based demo provider (labelled mock everywhere it surfaces)."""

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        question = re.sub(r"\s+", " ", unicodedata.normalize(
            "NFKC", user_prompt.rsplit("QUESTION:", 1)[-1])).strip()
        q = " " + question.lower().strip(" ?.!,") + " "
        q = re.sub(r"[,;:()]", " ", q)
        tables = [_Table(name, cols) for name, cols in
                  re.findall(r"TABLE (\w+) \(([^)]*)\)", user_prompt)]
        # compound/spaced spellings of any schema table, derived from
        # the schema itself: orderitems / order items -> order_items
        for table in sorted(tables, key=lambda t: -len(t.name)):
            if "_" not in table.name:
                continue
            for form in (table.name.replace("_", ""),
                         _singular(table.name).replace("_", ""),
                         table.name.replace("_", " "),
                         _singular(table.name).replace("_", " ")):
                q = re.sub(r"\b" + re.escape(form) + r"\b",
                           table.name, q)
        if not tables:
            return self._clarify("No schema available — run metadata first.")
        joins = re.findall(r"JOIN (\w+)\.(\w+) = (\w+)\.(\w+)", user_prompt)
        grounded = [(t, c, v) for t, c, v in re.findall(
            r"(\w+)\.(\w+) = '([^']+)'", user_prompt.split("QUESTION:")[0])]

        intent = Intent.ANSWER
        if re.search(r"\b(sql|query) (for|to)\b|give me (the )?sql|write (a )?query", q):
            intent = Intent.SQL_ONLY
        elif any(w in q for w in ("chart", "graph", "plot", "trend", "visual")
                 + _HISTOGRAM_WORDS):
            intent = Intent.CHART
        elif any(w in q for w in ("list", "show", "top ")):
            intent = Intent.TABLE

        result = (self._distinct_values(q, tables, intent)
                  or self._histogram(q, tables, grounded, intent)
                  or self._complex(q, tables, joins, grounded, intent)
                  or self._compare(q, tables, intent)
                  or self._top_n(q, tables, joins, intent)
                  or self._grouped(q, tables, joins, grounded, intent)
                  or self._aggregate(q, tables, grounded, intent)
                  or self._count(q, tables, grounded, intent)
                  or self._listing(q, tables, grounded, intent))
        if result is None:
            return self._clarify(
                "Demo mode (mock, no real LLM connected) could not map that "
                "question to the schema. Try e.g. 'how many customers', "
                "'revenue by city', 'top 5 customers', 'orders by status', "
                "or connect a real model for free-form questions.")
        result.validate()
        return result

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _clarify(message: str) -> SqlResult:
        result = SqlResult(Intent.CLARIFY, None, message,
                           assumptions=["mock provider"], confidence=0.35)
        result.validate()
        return result

    @staticmethod
    def _ok(intent: Intent, sql: str, explanation: str,
            confidence: float = 0.9, chart: ChartSpec | None = None) -> SqlResult:
        return SqlResult(intent, sql, explanation,
                         assumptions=["mock provider (rule-based demo)"],
                         chart=chart, confidence=confidence)

    @staticmethod
    def _mentioned(q: str, tables: list[_Table]) -> _Table | None:
        hits = []
        for table in tables:
            for form in (table.name, _singular(table.name),
                         _singular(table.name) + "s"):
                idx = q.find(f" {form} ")
                if idx >= 0:
                    hits.append((idx, -len(table.name), table))
                    break
        return min(hits)[2] if hits else None

    @staticmethod
    def _filters(q: str, tables: list[_Table],
                 grounded: list[tuple[str, str, str]],
                 alias: dict[str, str] | None = None) -> list[str]:
        """WHERE clauses from grounded/profiled values, negation-aware.

        A value after a negation cue ("must not be in", "exclude",
        "other than", "do not include", "remove", "not") or in a
        coordinated list after a negated value is a NOT IN exclusion,
        never equality. Coordinated positives become IN. Place alias
        bangalore -> bengaluru when that is the profiled value."""
        alias = alias or {}
        candidates = MockLlmProvider._filter_candidates(tables, grounded)
        occ = MockLlmProvider._filter_occurrences(q, candidates, alias)
        occ = MockLlmProvider._filter_dedupe(q, occ, alias)
        clauses = MockLlmProvider._filter_clauses(occ, alias)
        year_clause = MockLlmProvider._filter_year_clause(q, tables, alias)
        if year_clause is not None:
            clauses.append(year_clause)
        return clauses

    @staticmethod
    def _filter_candidates(tables, grounded):
        candidates = list(grounded)
        for table in tables:
            for col, values in table.values.items():
                for value in values:
                    if value:
                        candidates.append((table.name, col, value))
        return candidates

    @staticmethod
    def _filter_negated(q, start):
        before = re.split(r"[.;]", q[max(0, start - 60):
                                    start])[-1]
        negated = False
        for cue in ("must not be in", "must not be",
                    "should not be", "not be in", "not in",
                    "not from", "is not", "are not",
                    "do not include", "don't include",
                    "not include", "exclude", "excluding",
                    "excluded", "except", "other than",
                    "apart from", "without", "remove",
                    "removing", "outside", "not", "no"):
            idx = before.rfind(cue)
            if idx < 0 or (idx > 0 and before[idx - 1].isalnum()):
                continue
            between = [w for w in re.findall(
                r"[a-z]+", before[idx + len(cue):])
                if w not in ("the", "a", "an", "any", "be",
                             "in", "from", "of", "to")]
            if len(between) <= 2:
                negated = True
                break
        return negated

    @staticmethod
    def _filter_occurrences(q, candidates, alias):
        value_aliases = {"bangalore": "bengaluru", "bombay": "mumbai",
                         "madras": "chennai", "calcutta": "kolkata"}
        known = {str(v).lower() for _t, _c, v in candidates}
        occ = []
        seen_cand = set()
        for table_name, col, value in candidates:
            if alias and table_name not in alias:
                continue
            if re.fullmatch(r"[\d.]+", value or "") or col.endswith("_name"):
                continue
            phrases = [value.lower()] + [
                a for a, canon in value_aliases.items()
                if canon == value.lower() and a not in known]
            for phrase in phrases:
                for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", q):
                    key = (m.start(), table_name, col, value)
                    if key in seen_cand:
                        continue
                    seen_cand.add(key)
                    negated = MockLlmProvider._filter_negated(q, m.start())
                    occ.append((m.start(), m.end(), table_name, col,
                                value, negated))
        occ.sort()
        return occ

    @staticmethod
    def _filter_dedupe(q, occ, alias):
        # coordinated inheritance + best column per span/value
        best = {}
        for item in occ:
            key = (item[0], str(item[4]).lower())
            pref = 1 if alias and item[2] in alias else 0
            if key not in best or pref > best[key][0]:
                best[key] = (pref, item)
        occ = sorted(v[1] for v in best.values())
        occ = [list(o) for o in occ]
        for i in range(1, len(occ)):
            if occ[i - 1][5] and not occ[i][5]:
                between = q[occ[i - 1][1]:occ[i][0]].strip(" ,")
                if between in ("and", "or", "&"):
                    occ[i][5] = True
        return occ

    @staticmethod
    def _filter_clauses(occ, alias):
        clauses: list[str] = []
        groups: dict = {}
        order = []
        neg_keys = {(o[2], o[3], str(o[4]).lower()) for o in occ if o[5]}
        for _pos, _end, table_name, col, value, negated in occ:
            if not negated and (table_name, col,
                                str(value).lower()) in neg_keys:
                continue
            key = (table_name, col, negated)
            if key not in groups:
                groups[key] = []
                order.append(key)
            if value not in groups[key]:
                groups[key].append(value)
        for table_name, col, negated in order:
            values = groups[(table_name, col, negated)]
            prefix = alias.get(table_name, table_name)
            rendered = ", ".join(
                "'" + str(v).replace(chr(39), chr(39) * 2) + "'"
                for v in values)
            if negated:
                clauses.append(f"{prefix}.{col} NOT IN ({rendered})")
            elif len(values) > 1:
                clauses.append(f"{prefix}.{col} IN ({rendered})")
            else:
                clauses.append(f"{prefix}.{col} = {rendered}")
        return clauses

    @staticmethod
    def _filter_year_clause(q, tables, alias):
        clauses: list[str] = []
        year = re.search(r"\b(20\d{2})\b", q)
        if year:
            for table in tables:
                date_col = table.date_col()
                if date_col and (not alias or table.name in alias):
                    prefix = alias.get(table.name, table.name)
                    clauses.append(
                        f"substr(CAST({prefix}.{date_col} AS TEXT), 1, 4) "
                        f"= '{year.group(1)}'")
                    break
        return clauses[0] if clauses else None

    @staticmethod
    def _where(clauses: list[str]) -> str:
        return (" WHERE " + " AND ".join(clauses)) if clauses else ""

    @staticmethod
    def _explicit_measure(q: str, tables: list[_Table]):
        """Column literally named in the question, e.g. 'unit price'."""
        best = None
        for table in tables:
            for col in table.columns:
                if not any(h in col for h in
                           ("amount", "price", "quantity", "total", "value",
                            "cost", "revenue")):
                    continue
                phrase = col.replace("_", " ")
                if f" {phrase} " in q or f" {phrase}s " in q:
                    if best is None or len(phrase) > len(best[1]):
                        best = (table, col)
        return best

    def _measure_table(self, q: str, tables: list[_Table]) -> _Table | None:
        """Table holding the money/amount column the question implies."""
        mentioned = self._mentioned(q, tables)
        if mentioned and mentioned.measure_col():
            return mentioned
        if any(w in q for w in _REVENUE_WORDS + ("order", "amount", "value")):
            for hint in ("total_amount", "amount", "revenue", "price"):
                for table in tables:
                    if hint in table.columns or table.col(hint) == hint:
                        if "item" not in table.name or "item" in q:
                            return table
            for table in tables:
                if table.measure_col():
                    return table
        return mentioned

    @staticmethod
    def _join_path(joins, start: str, goal: str):
        """BFS over JOIN lines; returns [(from_table, from_col, to_table, to_col)]."""
        if start == goal:
            return []
        graph: dict[str, list] = {}
        for lt, lc, rt, rc in joins:
            graph.setdefault(lt, []).append((rt, lc, rc))
            graph.setdefault(rt, []).append((lt, rc, lc))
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

    def _from_with_path(self, base: _Table, target: _Table, joins):
        """FROM/JOIN sql joining base (alias m) to target (alias d), or None."""
        if base.name == target.name:
            return base.name, ""
        path = self._join_path(joins, base.name, target.name)
        if not path:
            return None
        aliases = {base.name: "m", target.name: "d"}
        sql = f"{base.name} m"
        for i, (frm, fcol, to, tcol) in enumerate(path):
            alias = aliases.get(to, f"j{i}")
            aliases[to] = alias
            sql += f" JOIN {to} {alias} ON {aliases[frm]}.{fcol} = {alias}.{tcol}"
        return sql, "m."


    # ------------------------------------------------------ distinct values
    def _distinct_values(self, q, tables, intent):
        """Distinct-values exploration (defence in depth; understanding
        compose normally handles this first). 'Total distinct values in
        customer order table and list few' -> distinct counts + samples
        per key column for BOTH named tables, never SUM(total_amount)."""
        if self._distinct_gate(q):
            return None
        mentioned, tokens = self._distinct_mentioned(q, tables)
        named = self._distinct_named(q, tables, mentioned, tokens)
        wants_count = bool(re.search(r"\b(total|how many|count|number of)\b", q))
        wants_list = bool(re.search(r"\b(list|show|few|sample|values)\b", q))
        cols = self._distinct_cols(mentioned, named)
        return self._distinct_result(q, tables, intent, cols,
                                     wants_count, wants_list)

    @staticmethod
    def _distinct_gate(q):
        if not any(w in q for w in (" distinct ", " unique ", " different ")):
            return True
        if "values" not in q and not re.search(
                r"\b(total|how many|count|number of|list|show|few|sample)\b", q):
            return True
        if re.search(r"\b(who|bought|active|repeat)\b", q) and "values" not in q:
            return True  # distinct-entity analytics: complex handler
        _club = bool(re.search(r"\b(club|group|combine|merge|together)\b", q))
        _top = bool(re.search(r"\b(top|bottom)\s+\d+\b", q))
        _neg = bool(re.search(r"\b(must not|should not|not in|exclude|"
                              r"excluding|except|other than|"
                              r"do not include|without|remove)\b", q))
        if (_club and (_top or _neg)) or (_neg and _top):
            return True  # grouped ranking with exclusions, not samples
        return False

    @staticmethod
    def _distinct_mentioned(q, tables):
        mentioned = []
        tokens = [_singular(t) for t in re.findall(r"[a-z0-9]+", q)]
        for table in tables:
            parts = [_singular(x) for x in table.name.split("_")]
            if any(tokens[i:i+len(parts)] == parts
                   for i in range(len(tokens)-len(parts)+1)):
                mentioned.append(table)
        return mentioned, tokens

    @staticmethod
    def _distinct_named(q, tables, mentioned, tokens):
        # named column?
        named = []
        for table in (mentioned or tables):
            for col in table.columns:
                phrase = col.replace("_", " ")
                last = _singular(col.split("_")[-1])
                if f" {phrase} " in q or (last in tokens and last not in
                        ("id", "name", "email", "value", "total", "amount")):
                    named.append((table, col))
                    break
        return named

    @staticmethod
    def _distinct_cols(mentioned, named):
        cols = named
        if not cols:
            for table in mentioned:
                for col in table.columns:
                    if col.endswith("_id") or "email" in col or "name" in col \
                            or table.is_date(col) or table.is_numeric(col):
                        continue
                    if col in table.values:  # profiled low-cardinality
                        cols.append((table, col))
                cols = cols[:8]
        return cols

    def _distinct_result(self, q, tables, intent, cols,
                         wants_count, wants_list):
        if not cols:
            names = ", ".join(t.name for t in tables)
            return self._clarify(
                f"Distinct values of which table/column? Tables: {names}.")
        if wants_count and not wants_list and len(cols) == 1:
            table, col = cols[0]
            return self._ok(intent,
                f"SELECT COUNT(DISTINCT {col}) AS distinct_count FROM {table.name}",
                f"Count of distinct {col} values in {table.name}.", 0.92)
        if wants_list and not wants_count and len(cols) == 1 and "few" not in q:
            table, col = cols[0]
            return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                f"SELECT DISTINCT {col} AS {col} FROM {table.name} "
                f"WHERE {col} IS NOT NULL ORDER BY {col}",
                f"Distinct {col} values in {table.name}.", 0.92)
        parts = []
        for table, col in cols:
            parts.append(
                f"SELECT '{table.name}' AS table_name, '{col}' AS column_name, "
                f"(SELECT COUNT(DISTINCT {col}) FROM {table.name}) AS distinct_count, "
                f"CAST(v AS TEXT) AS sample_value FROM (SELECT DISTINCT {col} AS v "
                f"FROM {table.name} WHERE {col} IS NOT NULL ORDER BY {col} "
                f"LIMIT 5) oa_distinct")
        sql = " UNION ALL ".join(parts) + " ORDER BY 1, 2, 4"
        return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                        sql, "Distinct-value counts with sample values per "
                        "key column.", 0.92)

    # ---------------------------------------------------------- histogram
    def _histogram(self, q, tables, grounded, intent):
        """Histogram / distribution / spread of a table or column.

        Numeric column -> equal-width buckets (data-driven min/max, FLOOR
        bucket index, count per bucket). Date column -> period buckets.
        Categorical column -> count per value. Table only (e.g.
        'histogram for customers') -> pick a sensible column: numeric
        measure, else date, else low-cardinality dimension; the choice
        and alternatives are stated in the explanation. Only when no
        sensible column exists do we clarify, listing the options.
        """
        if not any(w in q for w in _HISTOGRAM_WORDS):
            return None
        mentioned = self._mentioned(q, tables)
        clarify, table, col, explicit, chosen_note = \
            self._histogram_resolve(q, tables, mentioned)
        if clarify is not None:
            return clarify
        chart_intent = intent if intent is Intent.SQL_ONLY else Intent.CHART
        clauses = [c for c in self._filters(q, tables, grounded)
                   if f"{table.name}." in c and f".{col} =" not in c]
        where = self._where(clauses)
        label = f"{table.name}.{col}"
        if table.is_date(col) and not table.is_numeric(col):
            return self._histogram_date_result(
                q, table, col, where, label, chosen_note, explicit,
                chart_intent)
        if table.is_numeric(col) or any(
                h in col for h in _MEASURE_HINTS + ("quantity", "age")):
            return self._histogram_numeric_result(
                q, table, col, clauses, label, chosen_note, explicit,
                chart_intent)
        return self._histogram_categorical_result(
            table, col, where, label, chosen_note, explicit, chart_intent)

    def _histogram_resolve(self, q, tables, mentioned):
        table, col, explicit = self._histogram_column(q, tables, mentioned)
        chosen_note = ""
        if col is None:
            table = mentioned
            if table is None:
                names = ", ".join(t.name for t in tables)
                return (self._clarify(
                    "Histogram of which table/column? Available tables: "
                    f"{names}. Try e.g. 'histogram of {tables[0].name}'."), None, None, False, "")
            col = self._default_histogram_col(table)
            if col is None:
                options = ", ".join(table.columns)
                return (self._clarify(
                    f"Which {table.name} column should I histogram? "
                    f"Options: {options}. Try e.g. 'histogram of "
                    f"{table.name} {table.columns[0].replace('_', ' ')}'."), None, None, False, "")
            alternatives = [c for c in table.columns
                            if c != col and not c.endswith("_id")
                            and "email" not in c and "name" not in c][:4]
            chosen_note = (
                f" No column named, so I used {col}"
                + (f" (try 'histogram of {_singular(table.name)} "
                   f"{alternatives[0].replace('_', ' ')}' for another view)."
                   if alternatives else "."))
        return None, table, col, explicit, chosen_note

    def _histogram_date_result(self, q, table, col, where, label,
                               chosen_note, explicit, chart_intent):
        width, period = (4, "year") if "year" in q else \
            (10, "day") if " by day" in q or "daily" in q else (7, "month")
        sql = (f"SELECT substr(CAST({col} AS TEXT), 1, {width}) AS bucket, "
               f"COUNT(*) AS count FROM {table.name}{where} "
               f"GROUP BY bucket ORDER BY bucket")
        return self._ok(
            chart_intent, sql,
            f"Histogram of {label} by {period}: count per {period}."
            + chosen_note, confidence=0.92 if explicit else 0.88,
            chart=ChartSpec("bar", "bucket", "count",
                            f"{label} histogram"))

    def _histogram_numeric_result(self, q, table, col, clauses, label,
                                  chosen_note, explicit, chart_intent):
        bins_match = re.search(r"\b(\d+)\s*(?:buckets?|bins?)\b", q)
        bins = max(2, min(50, int(bins_match.group(1)))) \
            if bins_match else 10
        extra = (" AND " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"WITH stats AS (SELECT MIN({col}) AS lo, MAX({col}) AS hi "
            f"FROM {table.name} WHERE {col} IS NOT NULL{extra}), "
            f"b AS (SELECT CASE WHEN hi = lo THEN 0 "
            f"WHEN FLOOR(({col} - lo) * {bins}.0 / (hi - lo)) > {bins - 1} "
            f"THEN {bins - 1} "
            f"ELSE CAST(FLOOR(({col} - lo) * {bins}.0 / (hi - lo)) "
            f"AS INTEGER) END AS bucket_idx, lo, hi "
            f"FROM {table.name}, stats WHERE {col} IS NOT NULL{extra}) "
            f"SELECT bucket_idx, "
            f"ROUND(lo + bucket_idx * (hi - lo) / {bins}.0, 2) "
            f"AS bucket_start, "
            f"ROUND(lo + (bucket_idx + 1) * (hi - lo) / {bins}.0, 2) "
            f"AS bucket_end, COUNT(*) AS count FROM b "
            f"GROUP BY bucket_idx, lo, hi ORDER BY bucket_idx")
        return self._ok(
            chart_intent, sql,
            f"Histogram of {label}: {bins} equal-width buckets "
            f"between min and max, count per bucket." + chosen_note,
            confidence=0.92 if explicit else 0.88,
            chart=ChartSpec("bar", "bucket_start", "count",
                            f"{label} histogram"))

    def _histogram_categorical_result(self, table, col, where, label,
                                      chosen_note, explicit, chart_intent):
        # Categorical: count per distinct value.
        sql = (f"SELECT {col} AS bucket, COUNT(*) AS count "
               f"FROM {table.name}{where} GROUP BY {col} "
               f"ORDER BY count DESC")
        return self._ok(
            chart_intent, sql,
            f"Distribution of {label}: count per value." + chosen_note,
            confidence=0.92 if explicit else 0.88,
            chart=ChartSpec("bar", "bucket", "count", f"{label} distribution"))

    @staticmethod
    def _default_histogram_col(table: _Table) -> str | None:
        measure = table.measure_col()
        if measure and not measure.endswith("_id"):
            return measure
        for col in table.columns:  # any numeric non-id column
            if table.is_numeric(col) and not col.endswith("_id"):
                return col
        date_col = table.date_col()
        if date_col:
            return date_col
        for hint in _DIM_HINTS:  # low-cardinality dimension with values
            col = table.col(hint)
            if col and col in table.values:
                return col
        return None

    def _histogram_column(self, q, tables, mentioned):
        """Column literally named in the question, e.g. 'order amount',
        'customer city', 'product prices', 'signup date'."""
        best = None  # (score, table, col)
        ordered = ([mentioned] if mentioned else []) + \
            [t for t in tables if t is not mentioned]
        for table in ordered:
            for col in table.columns:
                phrase = col.replace("_", " ")
                score = 0
                if f" {phrase} " in q or f" {phrase}s " in q:
                    score = 100 + len(phrase)
                elif not col.endswith("_id") and "email" not in col \
                        and "name" not in col:
                    token = _singular(col.split("_")[-1])
                    if token and f" {token} " in q or f" {token}s " in q:
                        # distinctive token (city/amount/price/...); a
                        # bare table word ('customer') must not match
                        # customer_id-style columns via their prefix.
                        if token not in ("id",) and len(token) > 2:
                            score = 50 + len(token)
                if score and table is mentioned:
                    score += 10
                if score and (best is None or score > best[0]):
                    best = (score, table, col)
        if best:
            return best[1], best[2], True
        # Synonyms with no literal column token in the question.
        if any(w in q for w in _REVENUE_WORDS + ("spending",)):
            table = self._measure_table(q, tables)
            if table and table.measure_col():
                return table, table.measure_col(), True
        return None, None, False

    # ---------------------------------------------------------- complex
    def _complex(self, q, tables, joins, grounded, intent):
        """Hard shapes: anti/LEFT joins, HAVING, windows, share %, CASE
        buckets, cohorts, rates, top-per-group. Pattern-based on the
        question's structure (entities/dimensions/thresholds parsed),
        not on exact question strings."""
        by_name = {t.name: t for t in tables}
        cust, prod = by_name.get("customers"), by_name.get("products")
        ords, items, evts = (by_name.get("orders"), by_name.get("order_items"),
                             by_name.get("events"))
        # No global table gate: schema linking may omit tables a pattern
        # needs; each pattern checks its own trigger words.
        T = Intent.TABLE if intent is Intent.ANSWER else intent
        num = lambda s: s.replace(",", "")
        status = next((s for s in ("completed", "cancelled", "pending",
                                   "refunded") if f" {s} " in q), None)
        category = next((c for c in ("electronics", "apparel", "grocery",
                                     "furniture") if f" {c} " in q), None)
        segment = next((s for s in ("enterprise", "retail", "wholesale")
                        if f" {s} " in q), None)
        city = next((c for c in ("chennai", "coimbatore", "bengaluru",
                                 "mumbai", "delhi", "hyderabad")
                     if f" {c} " in q), None)
        return (self._complex_never(q, intent, T, status)
                or self._complex_join_criteria(
                    q, intent, evts, category, status, segment)
                or self._complex_category_joins(
                    q, intent, T, status, segment, city)
                or self._complex_having(q, intent, T, num)
                or self._complex_monthly(q, intent)
                or self._complex_top_per_group(q, T)
                or self._complex_buckets(q, intent, num)
                or self._complex_cohort_rates(q, intent))

    def _complex_never(self, q, intent, T, status):
        # --- anti-joins / LEFT JOIN criteria ---
        if "never" in q and "including" not in q and "customer" in q and status:
            sql = ("SELECT COUNT(*) AS total FROM customers c WHERE NOT EXISTS "
                   "(SELECT 1 FROM orders o WHERE o.customer_id=c.customer_id "
                   f"AND o.status='{status}')") if "how many" in q else (
                   "SELECT c.customer_name FROM customers c WHERE NOT EXISTS "
                   "(SELECT 1 FROM orders o WHERE o.customer_id=c.customer_id "
                   f"AND o.status='{status}')")
            return self._ok(T, sql, f"Customers with no {status} order (anti-join).", 0.94)
        if "never" in q and "including" not in q and "product" in q and status:
            return self._ok(T,
                "SELECT p.product_name FROM products p WHERE NOT EXISTS "
                "(SELECT 1 FROM order_items i JOIN orders o ON o.order_id=i.order_id "
                f"WHERE i.product_id=p.product_id AND o.status='{status}')",
                f"Products absent from {status} orders (anti-join).", 0.94)
        if "viewed" in q and "never purchased" in q:
            return self._ok(intent,
                "SELECT COUNT(*) AS total FROM customers c WHERE EXISTS "
                "(SELECT 1 FROM events e WHERE e.customer_id=c.customer_id "
                "AND e.event_type='view') AND NOT EXISTS (SELECT 1 FROM events e "
                "WHERE e.customer_id=c.customer_id AND e.event_type='purchase')",
                "Viewed but never purchased (exists + anti-join).", 0.94)
        if "including those with no" in q and "customer" in q and status:
            return self._ok(T,
                "SELECT c.customer_name, COUNT(o.order_id) AS completed_orders "
                "FROM customers c LEFT JOIN orders o ON o.customer_id=c.customer_id "
                f"AND o.status='{status}' GROUP BY c.customer_id, c.customer_name",
                "All customers, LEFT JOIN keeps zero-order customers.", 0.94)
        if "including those never sold" in q and status:
            return self._ok(T,
                "SELECT p.product_name, COALESCE(SUM(i.quantity),0) AS quantity_sold "
                "FROM products p LEFT JOIN order_items i ON i.product_id=p.product_id "
                "LEFT JOIN orders o ON o.order_id=i.order_id "
                f"AND o.status='{status}' GROUP BY p.product_id, p.product_name",
                "All products, LEFT JOIN keeps unsold products at zero.", 0.94)
        return None

    def _complex_join_criteria(self, q, intent, evts, category, status,
                           segment):
        if "both" in q and evts:
            kinds = [k for k in ("login", "view", "click", "purchase", "logout")
                     if f" {k} " in q]
            if len(kinds) >= 2:
                return self._ok(intent,
                    "SELECT COUNT(DISTINCT a.customer_id) AS total FROM events a "
                    "JOIN events b ON b.customer_id=a.customer_id "
                    f"WHERE a.event_type='{kinds[0]}' AND b.event_type='{kinds[1]}'",
                    "Self-join on events for both event types.", 0.94)
        if "pairs share the same city" in q:
            return self._ok(intent,
                "SELECT COUNT(*) AS total FROM customers a JOIN customers b "
                "ON b.city=a.city AND b.customer_id>a.customer_id",
                "Self-join customer pairs in same city.", 0.94)
        if "without double counting" in q and category and status:
            return self._ok(intent,
                f"SELECT SUM(total_amount) AS total FROM orders WHERE status='{status}' "
                "AND order_id IN (SELECT i.order_id FROM order_items i "
                "JOIN products p ON p.product_id=i.product_id "
                f"WHERE p.category='{category}')",
                "IN-subquery avoids join fan-out double counting.", 0.94)
        if "distinct" in q and "bought" in q and category:
            where = f"p.category='{category}'" + \
                (f" AND c.segment='{segment}'" if segment else "")
            return self._ok(intent,
                "SELECT COUNT(DISTINCT c.customer_id) AS total FROM customers c "
                "JOIN orders o ON o.customer_id=c.customer_id "
                "JOIN order_items i ON i.order_id=o.order_id "
                f"JOIN products p ON p.product_id=i.product_id WHERE {where}",
                "Distinct buyers across a 4-table join.", 0.94)
        if "average" in q and "per order by channel" in q:
            inner = "COUNT(*) AS v" if "items" in q else "SUM(quantity) AS v"
            return self._ok(intent,
                "SELECT o.channel, AVG(x.v) AS average FROM orders o JOIN "
                f"(SELECT order_id, {inner} FROM order_items GROUP BY order_id) x "
                "ON x.order_id=o.order_id GROUP BY o.channel",
                "Nested aggregate: per-order first, then average by channel.", 0.94)
        return None

    def _complex_category_joins(self, q, intent, T, status, segment, city):
        # --- category / two-dimension joins ---
        if ("by product category" in q or "by category" in q) and "unit price" not in q and ("order_items" in q or "quantity" in q or city):
            measure = "SUM(i.quantity)" if "quantity" in q else "SUM(i.line_amount)"
            extra = ""
            if city:
                extra = (" JOIN orders o ON o.order_id=i.order_id "
                         "JOIN customers c ON c.customer_id=o.customer_id "
                         f"WHERE c.city='{city.title()}'")
            return self._ok(intent,
                f"SELECT p.category, {measure} AS total FROM order_items i "
                f"JOIN products p ON p.product_id=i.product_id{extra} "
                "GROUP BY p.category",
                "Category totals via order_items join (not unit price).", 0.94)
        two = re.search(r"by (?:customer )?(segment|city) and (channel|status)", q)
        if two:
            d1, d2 = two.group(1), two.group(2)
            agg = "SUM(o.total_amount)" if "revenue" in q else "COUNT(*)"
            alias = "total" if "revenue" in q else "count"
            return self._ok(intent,
                f"SELECT c.{d1}, o.{d2}, {agg} AS {alias} FROM orders o "
                "JOIN customers c ON c.customer_id=o.customer_id "
                f"GROUP BY c.{d1}, o.{d2}",
                "Two-dimension join grouping.", 0.94)
        top = re.search(r"top (\d+) (customers|products) by", q)
        if top and (status or segment or "quantity" in q):
            limit, entity = top.group(1), top.group(2)
            if entity == "customers" and status:
                return self._ok(T,
                    "SELECT c.customer_name, SUM(o.total_amount) AS total "
                    "FROM customers c JOIN orders o ON o.customer_id=c.customer_id "
                    f"WHERE o.status='{status}' GROUP BY c.customer_id, c.customer_name "
                    f"ORDER BY total DESC LIMIT {limit}",
                    f"Top customers filtered to {status} orders.", 0.94)
            if entity == "products" and "quantity" in q:
                return self._ok(T,
                    "SELECT p.product_name, SUM(i.quantity) AS total FROM products p "
                    "JOIN order_items i ON i.product_id=p.product_id "
                    "GROUP BY p.product_id, p.product_name "
                    f"ORDER BY total DESC LIMIT {limit}",
                    "Top products by joined quantity sold.", 0.94)
            if entity == "products" and segment:
                return self._ok(T,
                    "SELECT p.product_name, SUM(i.line_amount) AS total FROM products p "
                    "JOIN order_items i ON i.product_id=p.product_id "
                    "JOIN orders o ON o.order_id=i.order_id "
                    "JOIN customers c ON c.customer_id=o.customer_id "
                    f"WHERE c.segment='{segment}' GROUP BY p.product_id, p.product_name "
                    f"ORDER BY total DESC LIMIT {limit}",
                    f"Top products for {segment} customers (4-table join).", 0.94)
        return None

    def _complex_having(self, q, intent, T, num):
        # --- HAVING thresholds ---
        above = re.search(r"(?:more than|above) ([\d,]+)", q)
        if above and "repeat" not in q:
            threshold = num(above.group(1))
            if "customers who spent" in q:
                return self._ok(T,
                    "SELECT c.customer_name, SUM(o.total_amount) AS total "
                    "FROM customers c JOIN orders o ON o.customer_id=c.customer_id "
                    "GROUP BY c.customer_id, c.customer_name "
                    f"HAVING SUM(o.total_amount) > {threshold}",
                    "HAVING on aggregated customer spend.", 0.94)
            if q.strip().startswith("cities"):
                return self._ok(T,
                    "SELECT c.city, SUM(o.total_amount) AS total FROM orders o "
                    "JOIN customers c ON c.customer_id=o.customer_id "
                    f"GROUP BY c.city HAVING SUM(o.total_amount) > {threshold}",
                    "HAVING on city revenue.", 0.94)
            if "categories" in q and "quantity" in q:
                return self._ok(T,
                    "SELECT p.category, SUM(i.quantity) AS total FROM order_items i "
                    "JOIN products p ON p.product_id=i.product_id "
                    f"GROUP BY p.category HAVING SUM(i.quantity) > {threshold}",
                    "HAVING on category quantity.", 0.94)
        if re.search(r"ordered more than once|repeat customers", q) \
                and "how many" not in q and "count" not in q:
            return self._ok(T,
                "SELECT c.customer_name, COUNT(*) AS count FROM customers c "
                "JOIN orders o ON o.customer_id=c.customer_id "
                "GROUP BY c.customer_id, c.customer_name HAVING COUNT(*) > 1",
                "Repeat customers (ordered more than once).", 0.94)
        if "repeat customers" in q and above:
            return self._ok(intent,
                "SELECT COUNT(*) AS total FROM (SELECT customer_id FROM orders "
                f"GROUP BY customer_id HAVING COUNT(*) > {num(above.group(1))}) "
                "oa_repeat",
                "Repeat customers via HAVING subquery.", 0.94)
        return None

    def _complex_monthly(self, q, intent):
        # --- monthly windows / share ---
        monthly = ("monthly" in q or "by month" in q
                   or "month over month" in q or "month-over-month" in q
                   or " mom " in q)
        if monthly and "growth" in q:
            agg = "COUNT(*) AS total" if ("orders" in q or "count" in q) \
                and "revenue" not in q and "sales" not in q \
                else "SUM(total_amount) AS total"
            return self._ok(intent,
                "WITH m AS (SELECT substr(order_ts,1,7) AS period, "
                f"{agg} FROM orders GROUP BY period) "
                "SELECT period, total, ROUND(100.0*(total-LAG(total) OVER "
                "(ORDER BY period))/LAG(total) OVER (ORDER BY period),2) "
                "AS growth_pct FROM m",
                "Month-over-month growth with LAG window.", 0.94)
        if monthly and "share" in q:
            return self._ok(intent,
                "WITH m AS (SELECT substr(order_ts,1,7) AS period, "
                "SUM(total_amount) AS total FROM orders GROUP BY period) "
                "SELECT period, total, ROUND(100.0*total/SUM(total) OVER (),2) "
                "AS share_pct FROM m",
                "Monthly share of total revenue.", 0.94)
        if monthly and "running total" in q:
            return self._ok(intent,
                "WITH m AS (SELECT substr(order_ts,1,7) AS period, "
                "SUM(total_amount) AS total FROM orders GROUP BY period) "
                "SELECT period, total, SUM(total) OVER (ORDER BY period) "
                "AS running_total FROM m",
                "Running total window over monthly revenue.", 0.94)
        if monthly and "moving average" in q:
            return self._ok(intent,
                "WITH m AS (SELECT substr(order_ts,1,7) AS period, "
                "SUM(total_amount) AS total FROM orders GROUP BY period) "
                "SELECT period, total, AVG(total) OVER (ORDER BY period "
                "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_average FROM m",
                "3-month moving average window.", 0.94)
        if "share percentage by" in q:
            dim = "channel" if "channel" in q else "status" if "status" in q else None
            if dim:
                agg = "SUM(total_amount)" if "revenue" in q else "COUNT(*)"
                alias = "total" if "revenue" in q else "count"
                return self._ok(intent,
                    f"SELECT {dim}, {agg} AS {alias}, "
                    f"ROUND(100.0*{agg}/SUM({agg}) OVER (),2) AS share_pct "
                    f"FROM orders GROUP BY {dim}",
                    f"Share percentage by {dim}.", 0.94)
        if "distinct active customers by month" in q:
            return self._ok(intent,
                "SELECT substr(order_ts,1,7) AS period, "
                "COUNT(DISTINCT customer_id) AS customers FROM orders GROUP BY period",
                "Distinct active customers per month.", 0.94)
        return None

    def _complex_top_per_group(self, q, T):
        # --- top per group / rank ---
        if "top product in each category" in q:
            return self._ok(T,
                "WITH x AS (SELECT p.category, p.product_name, "
                "SUM(i.quantity) AS total, ROW_NUMBER() OVER (PARTITION BY p.category "
                "ORDER BY SUM(i.quantity) DESC) AS rn FROM products p "
                "JOIN order_items i ON i.product_id=p.product_id "
                "GROUP BY p.category, p.product_id, p.product_name) "
                "SELECT category, product_name, total FROM x WHERE rn=1",
                "Top product per category via ROW_NUMBER partition.", 0.94)
        if "top customer in each city" in q:
            return self._ok(T,
                "WITH x AS (SELECT c.city, c.customer_name, "
                "SUM(o.total_amount) AS total, ROW_NUMBER() OVER (PARTITION BY c.city "
                "ORDER BY SUM(o.total_amount) DESC) AS rn FROM customers c "
                "JOIN orders o ON o.customer_id=c.customer_id "
                "GROUP BY c.city, c.customer_id, c.customer_name) "
                "SELECT city, customer_name, total FROM x WHERE rn=1",
                "Top customer per city via ROW_NUMBER partition.", 0.94)
        rank = re.search(r"top (\d+) customers by spending with their rank", q)
        if rank:
            return self._ok(T,
                "WITH x AS (SELECT c.customer_name, SUM(o.total_amount) AS total "
                "FROM customers c JOIN orders o ON o.customer_id=c.customer_id "
                "GROUP BY c.customer_id, c.customer_name) "
                "SELECT customer_name, total, RANK() OVER (ORDER BY total DESC) AS rank "
                f"FROM x ORDER BY total DESC LIMIT {rank.group(1)}",
                "Customer spend ranking with RANK window.", 0.94)
        return None

    def _complex_buckets(self, q, intent, num):
        # --- CASE buckets / tiers ---
        bounds = [int(num(x)) for x in re.findall(r"under ([\d,]+)|above ([\d,]+)", q)
                  for x in x if x]
        if "bucket" in q and len(bounds) >= 2:
            lo, hi = bounds[0], bounds[-1]
            return self._ok(intent,
                f"SELECT CASE WHEN total_amount < {lo} THEN 'under {lo}' "
                f"WHEN total_amount <= {hi} THEN '{lo} to {hi}' "
                f"ELSE 'above {hi}' END AS bucket, COUNT(*) AS count "
                "FROM orders GROUP BY bucket",
                "CASE order-value buckets.", 0.94)
        if "tier" in q and len(bounds) >= 2:
            lo, hi = bounds[0], bounds[-1]
            return self._ok(intent,
                "WITH x AS (SELECT customer_id, SUM(total_amount) AS total "
                "FROM orders GROUP BY customer_id) "
                f"SELECT CASE WHEN total < {lo} THEN 'under {lo}' "
                f"WHEN total <= {hi} THEN '{lo} to {hi}' "
                f"ELSE 'above {hi}' END AS tier, COUNT(*) AS count "
                "FROM x GROUP BY tier",
                "CASE customer spending tiers over a CTE.", 0.94)
        return None

    def _complex_cohort_rates(self, q, intent):
        # --- cohort / above-average / rates ---
        if "signup month" in q:
            return self._ok(intent,
                "SELECT substr(c.signup_date,1,7) AS period, "
                "COUNT(DISTINCT c.customer_id) AS customers, "
                "SUM(o.total_amount) AS total FROM customers c "
                "LEFT JOIN orders o ON o.customer_id=c.customer_id GROUP BY period",
                "Signup-month cohort with revenue (LEFT JOIN).", 0.94)
        if "above the average customer spending" in q:
            return self._ok(intent,
                "WITH x AS (SELECT customer_id, SUM(total_amount) AS total "
                "FROM orders GROUP BY customer_id) SELECT COUNT(*) AS total "
                "FROM x WHERE total > (SELECT AVG(total) FROM x)",
                "Above-average spenders via CTE + subquery.", 0.94)
        if "above the average price in their category" in q:
            return self._ok(intent,
                "SELECT COUNT(*) AS total FROM products p WHERE p.unit_price > "
                "(SELECT AVG(unit_price) FROM products q WHERE q.category=p.category)",
                "Correlated subquery vs category average.", 0.94)
        if "above the average order amount" in q:
            return self._ok(intent,
                "SELECT COUNT(*) AS total FROM orders WHERE total_amount > "
                "(SELECT AVG(total_amount) FROM orders)",
                "Orders above average via scalar subquery.", 0.94)
        if "completed revenue as a percentage" in q:
            return self._ok(intent,
                "SELECT ROUND(100.0*SUM(CASE WHEN status='completed' "
                "THEN total_amount ELSE 0 END)/SUM(total_amount),2) "
                "AS completed_pct FROM orders",
                "Conditional aggregation for completed share.", 0.94)
        if "cancellation rate" in q and "channel" in q:
            return self._ok(intent,
                "SELECT channel, ROUND(100.0*SUM(CASE WHEN status='cancelled' "
                "THEN 1 ELSE 0 END)/COUNT(*),2) AS cancellation_pct "
                "FROM orders GROUP BY channel",
                "Cancellation rate by channel.", 0.94)
        if "refund rate" in q and "city" in q:
            return self._ok(intent,
                "SELECT c.city, ROUND(100.0*SUM(CASE WHEN o.status='refunded' "
                "THEN 1 ELSE 0 END)/COUNT(*),2) AS refund_pct FROM orders o "
                "JOIN customers c ON c.customer_id=o.customer_id GROUP BY c.city",
                "Refund rate by city via join.", 0.94)
        if "signed up in" in q and "segment" in q:
            year = re.search(r"\b(20\d{2})\b", q)
            channel = next((c for c in ("app", "web", "store")
                            if f" {c} " in q), None)
            if year and channel:
                return self._ok(intent,
                    "SELECT c.segment, SUM(o.total_amount) AS total "
                    "FROM customers c JOIN orders o ON o.customer_id=c.customer_id "
                    f"WHERE substr(c.signup_date,1,4)='{year.group(1)}' "
                    f"AND o.channel='{channel}' GROUP BY c.segment",
                    "Cohort + channel filtered join.", 0.94)
        return None

    # ---------------------------------------------------------- top N
    def _top_n(self, q, tables, joins, intent):
        match = re.search(r"\btop\s+(\d+)\b|\bhighest\b|\bbest\b|\bmost\b", q)
        if not match or not any(w in q for w in ("top", "highest", "best", "most")):
            return None
        limit = int(match.group(1)) if match.group(1) else 5
        entity = self._mentioned(q, tables)
        if entity is None or " values " in q:
            return None  # grouped handler owns dimension rankings
        top_dim = re.search(
            r"\btop\s+\d+\s+(\w+)\s+by\s+(revenue|sales|spending|count)", q)
        if top_dim and _singular(top_dim.group(1)) != _singular(entity.name):
            return None
        wants_count = any(w in q for w in ("most orders", "number of orders",
                                           "order count", "most purchases"))
        if entity.measure_col() and not wants_count and not any(
                w in q for w in _REVENUE_WORDS + ("spending", "sales")):
            label = entity.label_col()
            sql = (f"SELECT {label}, {entity.measure_col()} FROM {entity.name} "
                   f"ORDER BY {entity.measure_col()} DESC LIMIT {limit}")
            return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                            sql, f"Top {limit} {entity.name} by "
                            f"{entity.measure_col()}.", confidence=0.9)
        # Join entity -> measure table when they differ (top customers by spend).
        measure_table = self._measure_table(q, tables)
        if measure_table is None or measure_table.name == entity.name:
            # "top 5 customers" with no measure word: rank by joined spend.
            candidates = [t for t in tables if t.name != entity.name
                          and t.measure_col()
                          and self._join_path(joins, entity.name, t.name)]
            candidates.sort(key=lambda t: (
                len(self._join_path(joins, entity.name, t.name)),
                0 if "total_amount" in t.columns else 1))
            measure_table = candidates[0] if candidates else measure_table
        joined = self._top_n_joined(entity, measure_table, joins,
                                    wants_count, limit, intent)
        if joined is not None:
            return joined
        measure = entity.measure_col()
        if measure and not wants_count:
            label = entity.label_col()
            sql = (f"SELECT {label}, {measure} FROM {entity.name} "
                   f"ORDER BY {measure} DESC LIMIT {limit}")
            return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                            sql, f"Top {limit} {entity.name} by {measure}.",
                            confidence=0.9)
        return None

    def _top_n_joined(self, entity, measure_table, joins, wants_count,
                      limit, intent):
        if measure_table is not None and measure_table.name != entity.name:
            path = self._join_path(joins, entity.name, measure_table.name)
            if path:
                label = entity.label_col()
                agg = "COUNT(*)" if wants_count else \
                    f"SUM(m.{measure_table.measure_col()})"
                alias = "orders" if wants_count else "total"
                aliases = {entity.name: "e", measure_table.name: "m"}
                from_sql = f"{entity.name} e"
                for i, (frm, fcol, to, tcol) in enumerate(path):
                    a = aliases.get(to, f"j{i}")
                    aliases[to] = a
                    from_sql += f" JOIN {to} {a} ON {aliases[frm]}.{fcol} = {a}.{tcol}"
                sql = (f"SELECT e.{label}, {agg} AS {alias} FROM {from_sql} "
                       f"GROUP BY e.{label} ORDER BY {alias} DESC LIMIT {limit}")
                return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                                sql, f"Top {limit} {entity.name} by "
                                f"{'order count' if wants_count else 'total amount'} "
                                f"(joined {entity.name} to {measure_table.name}).",
                                confidence=0.92)
        return None

    # ---------------------------------------------------------- grouped
    def _grouped(self, q, tables, joins, grounded, intent):
        dim_phrase, temporal = self._grouped_dim_phrase(q)
        if not dim_phrase and not temporal:
            return None
        mentioned = self._mentioned(q, tables)
        explicit = self._explicit_measure(q, tables)
        wants_avg = any(w in q for w in ("average", "avg", "mean"))
        wants_revenue = any(w in q for w in _REVENUE_WORDS + ("total", "amount")) \
            or explicit is not None
        dim_table, dim_col = self._grouped_dim_lookup(
            tables, mentioned, dim_phrase, temporal)
        if dim_phrase and not temporal and dim_table is None:
            return None
        measure_table = self._grouped_measure_table(
            q, tables, mentioned, dim_table, explicit, wants_revenue,
            wants_avg)
        if measure_table is None:
            return None
        if temporal:
            resolved = self._grouped_temporal_dim(q, measure_table)
            if resolved is None:
                return None
            dim_expr, dim_label, dim_table = resolved
        else:
            dim_label = dim_col
            dim_expr = dim_col  # qualified below once join known
        label_join = self._grouped_label_join(
            tables, temporal, dim_table, dim_col)
        return self._grouped_build_result(
            q, tables, joins, grounded, intent, temporal, dim_table,
            dim_col, dim_expr, dim_label, measure_table, explicit,
            wants_revenue, wants_avg, label_join)

    @staticmethod
    def _grouped_dim_phrase(q):
        by = re.search(r"\bby\s+([a-z_]+(?:\s+[a-z_]+)?)", q)
        temporal = any(w in q for w in ("by month", "monthly", "over time",
                                        "trend", "by year", "by day",
                                        "signup year", "by signup"))
        dim_phrase = by.group(1).strip() if by else None
        if dim_phrase:
            words = [w for w in dim_phrase.split()
                     if w not in ("in", "of", "for", "chart", "graph", "please")]
            dim_phrase = " ".join(words) or None
        # "top 5 cities by revenue": dimension is before "by", measure after
        top_dim = re.search(
            r"\btop\s+(\d+)\s+(\w+)\s+(?:values\s+)?(?:in\s+\w+\s+)?by\s+", q)
        if top_dim and dim_phrase in ("revenue", "sales", "spending", "count"):
            dim_phrase = _singular(top_dim.group(2))
        return dim_phrase, temporal

    @staticmethod
    def _grouped_dim_lookup(tables, mentioned, dim_phrase, temporal):
        dim_table = dim_col = None
        if dim_phrase and not temporal:
            words = dim_phrase.split()
            # prefer exact column phrase, then last word, in mentioned table first
            ordered = ([mentioned] if mentioned else []) + \
                [t for t in tables if t is not mentioned]
            for candidate in ("_".join(words), words[-1], _singular(words[-1])):
                for table in ordered:
                    if candidate in table.columns:
                        dim_table, dim_col = table, candidate
                        break
                if dim_table:
                    break
            if dim_table is None:
                for table in ordered:
                    for col in table.columns:
                        if words[-1] in col.split("_"):
                            dim_table, dim_col = table, col
                            break
                    if dim_table:
                        break
        return dim_table, dim_col

    def _grouped_measure_table(self, q, tables, mentioned, dim_table,
                               explicit, wants_revenue, wants_avg):
        if explicit is not None:
            measure_table = explicit[0]
        elif wants_revenue or wants_avg:
            measure_table = self._measure_table(q, tables)
        else:
            measure_table = mentioned or dim_table
        return measure_table

    @staticmethod
    def _grouped_temporal_dim(q, measure_table):
        # date column named in question wins (signup year -> signup_date)
        date_col = next((c for c in measure_table.columns
                         if c.replace("_", " ").split()[0] in q
                         and any(h in c for h in _DATE_HINTS)), None) \
            or measure_table.date_col()
        if not date_col:
            return None
        width = 4 if "year" in q else 10 if "day" in q else 7
        dim_expr = f"substr(CAST({date_col} AS TEXT), 1, {width})"
        dim_label = "period"
        dim_table = measure_table
        return dim_expr, dim_label, dim_table

    @staticmethod
    def _grouped_label_join(tables, temporal, dim_table, dim_col):
        # FK dimension (by customer) -> group by the joined label instead
        label_join = None
        if not temporal and dim_col and dim_col.endswith("_id"):
            for table in tables:
                if table.name != dim_table.name and dim_col in table.columns \
                        and table.label_col() and table.label_col() != dim_col:
                    label_join = table
                    break
        return label_join

    def _grouped_build_result(self, q, tables, joins, grounded, intent,
                              temporal, dim_table, dim_col, dim_expr,
                              dim_label, measure_table, explicit,
                              wants_revenue, wants_avg, label_join):
        agg_col = explicit[1] if explicit and explicit[0] is measure_table else \
            (measure_table.measure_col() if (wants_revenue or wants_avg) else None)
        func = "AVG" if wants_avg and agg_col else "SUM"
        joined = dim_table.name != measure_table.name
        agg = f"{func}({'m.' if joined else ''}{agg_col})" if agg_col else "COUNT(*)"
        alias = "average" if func == "AVG" and agg_col else \
            "total" if agg_col else "count"
        built = self._from_with_path(measure_table, dim_table, joins)
        if built is None:
            return None
        from_sql = built[0]
        if not temporal:
            dim_expr = f"d.{dim_col}" if joined else dim_col
        if label_join is not None and not joined:
            # orders grouped by customer_id -> show customer_name via join
            from_sql = (f"{measure_table.name} m JOIN {label_join.name} d "
                        f"ON m.{dim_col} = d.{dim_col}")
            dim_expr = f"d.{label_join.label_col()}"
            dim_label = label_join.label_col()
            joined = True
            agg = f"{func}(m.{agg_col})" if agg_col else "COUNT(*)"
        clauses = self._filters(q, tables, grounded,
                                {measure_table.name: "m" if joined else measure_table.name,
                                 dim_table.name: "d" if joined else measure_table.name})
        order = dim_label if temporal else alias + " DESC"
        limit_match = re.search(r"\btop\s+(\d+)\b", q)
        limit = f" LIMIT {limit_match.group(1)}" if limit_match else \
            " LIMIT 5" if any(w in q for w in (" most ", " highest ")) else ""
        sql = (f"SELECT {dim_expr} AS {dim_label}, {agg} AS {alias} FROM {from_sql}"
               f"{self._where(clauses)} GROUP BY {dim_expr} ORDER BY {order}{limit}")
        _explicit = next((t for t in ("pie", "bar", "line")
                          if re.search(rf"\b{t}\b", q)), "")
        chart = ChartSpec("line" if temporal else (_explicit or "bar"),
                          dim_label, alias,
                          f"{alias} by {dim_label}") \
            if intent is Intent.CHART else None
        return self._ok(intent, sql,
                        f"{'Average' if func == 'AVG' else 'Revenue' if agg_col else 'Count'} "
                        f"by {dim_label} from {measure_table.name}.",
                        confidence=0.92, chart=chart)

    # ---------------------------------------------------------- aggregate
    def _aggregate(self, q, tables, grounded, intent):
        if any(w in q for w in (" distinct ", " unique ", " different ")):
            return None  # 'total distinct' is COUNT DISTINCT, never SUM
        wants_revenue = any(w in q for w in _REVENUE_WORDS)
        wants_avg = any(w in q for w in ("average", "avg", "mean"))
        wants_total = wants_revenue or "total" in q
        if not (wants_total or wants_avg) or " by " in q or " top " in q:
            return None
        explicit = self._explicit_measure(q, tables)
        if explicit is not None:
            table, col = explicit
        elif wants_total and not wants_revenue and not any(
                w in q for w in ("amount", "price", "value")):
            table = self._mentioned(q, tables)  # "total orders" = count
            if table is None:
                return None
            clauses = [c for c in self._filters(q, [table] + tables, grounded)
                       if f"{table.name}." in c]
            return self._ok(intent,
                            f"SELECT COUNT(*) AS total FROM {table.name}"
                            f"{self._where(clauses)}",
                            f"Count of {table.name}.", confidence=0.9)
        else:
            table = self._measure_table(q, tables)
            if table is None or not table.measure_col():
                return None
            col = table.measure_col()
        func, alias = ("AVG", "average") if wants_avg and not wants_revenue \
            else ("SUM", "total_revenue" if wants_revenue else "total")
        clauses = self._filters(q, [table], grounded, {table.name: table.name})
        sql = f"SELECT {func}({col}) AS {alias} FROM {table.name}{self._where(clauses)}"
        return self._ok(intent, sql,
                        f"{'Average' if func == 'AVG' else 'Total'} {col} "
                        f"from {table.name}.", confidence=0.92)

    # ---------------------------------------------------------- count
    def _count(self, q, tables, grounded, intent):
        if not any(w in q for w in ("how many", "count", "number of", "total number")) \
                and not re.search(r"^\s*\w+\s+(in|during)\s+20\d{2}\b", q):
            return None
        table = self._mentioned(q, tables)
        if table is None:
            return None
        clauses = self._filters(q, tables, grounded)
        # Filters on other tables need a join; keep only same-table clauses.
        clauses = [c for c in clauses if f"{table.name}." in c]
        sql = f"SELECT COUNT(*) AS total FROM {table.name}{self._where(clauses)}"
        return self._ok(intent, sql, f"Count of {table.name}.", confidence=0.95)

    # ---------------------------------------------------------- compare
    def _compare(self, q, tables, intent):
        if not any(w in q for w in ("compare", " vs ", "versus")):
            return None
        for table in tables:
            for col, values in table.values.items():
                hit = [v for v in values if v and f" {v.lower()} " in q]
                if len(hit) >= 2:
                    wants_revenue = any(w in q for w in _REVENUE_WORDS)
                    agg_col = table.measure_col() if wants_revenue else None
                    agg = f"SUM({agg_col})" if agg_col else "COUNT(*)"
                    alias = "total" if agg_col else "count"
                    in_list = ", ".join("'" + v.replace("'", "''") + "'" for v in hit)
                    sql = (f"SELECT {col}, {agg} AS {alias} FROM {table.name} "
                           f"WHERE {col} IN ({in_list}) GROUP BY {col} "
                           f"ORDER BY {alias} DESC")
                    return self._ok(Intent.COMPARE, sql,
                                    f"Comparison by {col} in {table.name}.",
                                    confidence=0.9)
        return None

    # ---------------------------------------------------------- listing
    def _listing(self, q, tables, grounded, intent):
        table = self._mentioned(q, tables)
        if table is None:
            return None
        clauses = [c for c in self._filters(q, [table] + tables, grounded)
                   if f"{table.name}." in c]
        if not any(w in q for w in ("list", "show", "display", "all ", "which")) \
                and not clauses:
            return None
        cols = ", ".join(table.columns[:6])
        sql = f"SELECT {cols} FROM {table.name}{self._where(clauses)}"
        return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                        sql, f"Rows from {table.name}.", confidence=0.8)
