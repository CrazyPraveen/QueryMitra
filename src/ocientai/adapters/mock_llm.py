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
from types import SimpleNamespace

from ocientai.domain.models import ChartSpec, Intent, SqlResult
from ocientai.services.tuning import tune_list

# Words that signal a measure rather than a dimension/entity.
_REVENUE_WORDS = tuple(tune_list("mock", "revenue_words",
    ["revenue", "sales", "income", "earnings", "spending", "spent"]))
_MEASURE_HINTS = tuple(tune_list("mock", "measure_hints",
    ["amount", "price", "revenue", "total", "value", "cost", "charge", "fee"]))
_DIM_HINTS = tuple(tune_list("mock", "dimension_hints",
    ["city", "channel", "status", "category", "segment", "device",
     "type", "state", "country", "region", "name"]))
_DATE_HINTS = tuple(tune_list("mock", "date_hints",
    ["_ts", "_date", "date", "time", "_at"]))


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith("uses") and len(word) > 4:
        return word[:-2]
    if word.endswith("ses") and len(word) > 4:
        return word[:-1]
    return word[:-1] if word.endswith("s") and not word.endswith(
        ("ss", "us", "is")) and len(word) > 3 else word


def _plural(word: str) -> str:
    if word.endswith("y") and len(word) > 2 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


# Column-name morphology (same generic suffix language as the
# understanding layer; config/tuning.toml [mock] may extend these):
# vendor_id / payment_type = dimension, fare_amount = measure,
# signup_date = date, customer_name = label.  The base is the noun
# customers say: vendors, fare, signups, trips.
_ID_SUFFIX = set(tune_list("mock", "id_suffixes",
    ["id", "code", "key", "identifier", "no", "number"]))
_DIM_SUFFIX = set(tune_list("mock", "dimension_suffixes",
    ["type", "status", "category", "segment", "channel", "device",
     "state", "kind", "mode", "level", "class", "group", "flag",
     "tier", "grade", "priority", "region", "country", "city",
     "town", "location", "source", "method"]))
_MEASURE_SUFFIX = set(tune_list("mock", "measure_suffixes",
    ["amount", "price", "cost", "fee", "charge", "surcharge", "tax",
     "total", "value", "revenue", "sales", "quantity", "qty",
     "units", "count", "distance", "duration", "score", "rate",
     "weight", "length", "age", "salary", "income", "profit",
     "discount", "balance", "fare", "km", "mile", "miles",
     "minute", "second", "hour", "hours", "day", "days", "week",
     "weeks", "month", "months", "year", "years", "level",
     "strength", "capacity"]))
_DATE_SUFFIX = {"date", "time", "datetime", "timestamp", "ts", "at"}
_LABEL_SUFFIX = {"name", "title", "email", "phone", "address",
                 "description", "label", "url"}
_NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
                 "thirteen": 13, "fourteen": 14, "fifteen": 15,
                 "sixteen": 16, "seventeen": 17, "eighteen": 18,
                 "nineteen": 19, "twenty": 20, "thirty": 30,
                 "forty": 40, "fifty": 50, "sixty": 60,
                 "seventy": 70, "eighty": 80, "ninety": 90}
_MONTHS = {name: i + 1 for i, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}


def _col_parts(col: str) -> list[str]:
    return [_singular(p) for p in col.lower().split("_") if p]


def _col_kind(table, col: str) -> str:
    parts = _col_parts(col)
    if not parts:
        return "dimension"
    last = parts[-1]
    if col in table.pk or last in _ID_SUFFIX:
        return "id"
    if last in _DATE_SUFFIX or table.is_date(col):
        return "date"
    if last in _LABEL_SUFFIX or "email" in parts:
        return "label"
    if last in ("year", "month", "hour", "week", "day"):
        # numeric *_hours / *_years are measures, bare periods group
        return "measure" if table.is_numeric(col) and len(parts) > 1 \
            else "dimension"
    if last in _DIM_SUFFIX and not (
            table.is_numeric(col) and last in _MEASURE_SUFFIX):
        # numeric *_level is a measure; text *_level groups rows
        return "dimension"
    if table.is_numeric(col) or last in _MEASURE_SUFFIX:
        return "measure"
    return "dimension"


def _col_base(table, col: str) -> list[str]:
    parts = _col_parts(col)
    if len(parts) <= 1:
        return parts
    if _col_kind(table, col) == "date":
        return parts[:-1]
    if parts[-1] in (_ID_SUFFIX | _DATE_SUFFIX | _LABEL_SUFFIX
                     | _MEASURE_SUFFIX):
        return parts[:-1]
    if parts[-1] in _DIM_SUFFIX and len(parts) > 2:
        return parts[:-1]
    return parts


def _is_measure(table, col: str) -> bool:
    """SUM/AVG-eligible: never an id/type/dimension/label column."""
    return _col_kind(table, col) == "measure" and (
        table.is_numeric(col) or _col_parts(col)[-1] in _MEASURE_SUFFIX)


def _is_dimension(table, col: str) -> bool:
    return _col_kind(table, col) in ("dimension", "id", "label")


def _exact_numeric_measure(table, col: str, q: str) -> bool:
    """Numeric column named by its exact full phrase in ``q`` is a
    measure regardless of suffix (*_level, *_hours, *_strength)."""
    parts = _col_parts(col)
    if not parts or col in table.pk or parts[-1] in _ID_SUFFIX \
            or parts[-1] in (_DIM_SUFFIX - {"level"}):
        return False
    if not table.is_numeric(col):
        return False
    phrase = " ".join(parts)
    return f" {phrase} " in q or f" {phrase}s " in q


_NUMERIC_TYPES = tuple(tune_list("mock", "numeric_types",
    ["int", "real", "float", "double", "decimal", "numeric", "number", "money"]))
_HISTOGRAM_WORDS = tuple(tune_list("mock", "histogram_words",
    ["histogram", "distribution", "spread", "distributed"]))


class _Table:
    def __init__(self, name: str, cols_text: str):
        self.name = name
        self.columns: list[str] = []
        self.types: dict[str, str] = {}
        self.values: dict[str, list[str]] = {}
        self.pk: list[str] = []
        for chunk in cols_text.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = chunk.split()
            col = parts[0]
            self.columns.append(col)
            if len(parts) > 1:
                self.types[col] = parts[1].lower()
            if "PK" in parts[2:]:
                self.pk.append(col)
            match = re.search(r"values=([^\s]+)", chunk)
            if match:
                self.values[col] = match.group(1).split("|")

    def is_numeric(self, col: str) -> bool:
        return any(t in self.types.get(col, "") for t in _NUMERIC_TYPES)

    def is_date(self, col: str) -> bool:
        # token-based, never substring: uptime_hours is a measure
        return bool(set(_col_parts(col)) & _DATE_SUFFIX) or any(
            t in self.types.get(col, "") for t in ("date", "time", "timestamp"))

    def col(self, *hints: str) -> str | None:
        for hint in hints:
            for col in self.columns:
                if hint in col:
                    return col
        return None

    def measure_col(self) -> str | None:
        # revenue measure preference: grand/total amount first, then
        # amount-like measures; never id/type/dimension columns
        eligible = [c for c in self.columns if _is_measure(self, c)]
        for hint in ("total_amount", "grand_total", "amount_total",
                     "total", "amount", "revenue", "line_amount",
                     "line_charge", "charge_amount", "price", "value",
                     "cost", "charge", "fee", "fare"):
            for col in eligible:
                if col == hint or hint in col:
                    return col
        return eligible[0] if eligible else None

    def date_col(self) -> str | None:
        dates = [c for c in self.columns
                 if _col_kind(self, c) == "date"]
        if not dates:
            return self.col(*_DATE_HINTS)
        def score(col):
            parts = _col_parts(col)
            value = 0
            if "datetime" in parts or "timestamp" in parts:
                value += 3
            elif "ts" in parts or "time" in parts:
                value += 2
            if set(parts) & {"dropoff", "end", "finish", "complete"}:
                value -= 5
            return value
        return max(dates, key=score)

    def label_col(self) -> str | None:
        return self.col("name", "title") or (self.columns[0] if self.columns else None)


class MockLlmProvider:
    """Rule-based demo provider (labelled mock everywhere it surfaces)."""

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        raw = user_prompt.rsplit("QUESTION:", 1)[-1]
        # Correction retries append critic/execution feedback after the
        # question; it is not part of the question and its wording
        # ('has no GROUP BY') must not steer the rule engine.
        raw = re.split(r"\n(?:CRITIC ISSUES|EXECUTION ERROR|"
                       r"PREVIOUS ATTEMPT FAILED):", raw)[0]
        question = re.sub(r"\s+", " ", unicodedata.normalize(
            "NFKC", raw)).strip()
        q = " " + question.lower().strip(" ?.!,") + " "
        q = re.sub(r"[,;:()]", " ", q)
        tables = [_Table(name, cols) for name, cols in
                  re.findall(r"TABLE (?:\w+\.)?(\w+) \(([^)]*)\)", user_prompt)]
        # compound/spaced spellings of any schema table, derived from
        # the schema itself: joined/spaced spellings -> underscored name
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
        q = self._normalise_q(q, tables)
        dialect_match = re.search(r"DIALECT:\s*(\w+)", user_prompt)
        dialect = dialect_match.group(1).lower() if dialect_match \
            else "sqlite"

        intent = Intent.ANSWER
        if re.search(r"\b(sql|query) (for|to)\b|give me (the )?(only )?(sql|query)|only the (sql|query)|just the (sql|query)|write (a )?query|do not run|without running|sql only", q):
            intent = Intent.SQL_ONLY
        elif any(w in q for w in ("chart", "graph", "plot", "trend", "visual")
                 + _HISTOGRAM_WORDS):
            intent = Intent.CHART
        elif any(w in q for w in ("list", "show", "top ")):
            intent = Intent.TABLE

        # Composed shapes come from the understanding slot parser
        # (same engine, same order as the chat path: compose first,
        # mock heuristics for what it does not compose); a
        # recognised shape with ungrounded slots clarifies there
        # instead of degrading to a single aggregate here.
        complex_shape = bool(re.search(
            r"\b(cohort|retention|churn|pairs?|repeat|rank|"
            r"month-over-month|distinct active|share the same|"
            r"in their|spent above|spending above|priced above|"
            r"with their)\b", q)
            or re.search(r"\btop\b[^.]*\bin each\b", q)
            or re.search(r"\b\w+ rate\b[^.]*\bby\b", q)
            or re.search(r"\brevenue as a percentage of\b", q)
            or re.search(r"\b(bucket|tier)\s*:", q)
            or re.search(r"\bwith\b[^.]*\b(above|below|over|under)"
                         r"\s+\d", q)
            or (re.search(r"\baverage\b[^.]*\bper\s+(\w+)\b[^.]*"
                          r"\bby\b", q) and re.search(
                r"\baverage\b[^.]*\bper\s+(\w+)\b[^.]*\bby\b",
                q).group(1) in {
                    _singular(part) for table in tables
                    for part in table.name.split("_")}))
        result = None if complex_shape else self._understanding_result(
            question, tables, joins, grounded, intent, dialect,
            only_analytic=False)
        if result is None:
            result = (self._distinct_values(q, tables, intent)
                      or self._histogram(q, tables, grounded, intent)
                      or self._complex(q, tables, joins, grounded,
                                       intent)
                      or self._compare(q, tables, intent)
                      or self._top_n(q, tables, joins, intent)
                      or self._grouped(q, tables, joins, grounded,
                                       intent)
                      or self._aggregate(q, tables, grounded, intent)
                      or self._count(q, tables, grounded, intent)
                      or self._listing(q, tables, grounded, intent))
        if result is None and not complex_shape:
            result = self._understanding_result(
                question, tables, joins, grounded, intent, dialect,
                only_analytic=False)
        if result is None:
            example = tables[0].name
            return self._clarify(
                "Demo mode (mock, no real LLM connected) could not map that "
                f"question to the schema. Try e.g. 'how many {example}', "
                f"'top 5 {example}', or connect a real model for "
                "free-form questions.")
        if result.intent is Intent.CHART and result.chart is None:
            from dataclasses import replace as _replace
            result = _replace(result, intent=Intent.ANSWER)
        result.validate()
        return result

    @staticmethod
    def _normalise_q(q: str, tables) -> str:
        """Spelled numbers, plural catalog nouns and wise/separate
        grouping cues -> canonical slot wording, schema-derived."""
        schema_tokens = set()
        phrases = set()
        for table in tables:
            schema_tokens.update(_singular(p)
                                 for p in table.name.split("_"))
            phrases.add(table.name.replace("_", " "))
            for col in table.columns:
                schema_tokens.update(_col_parts(col))
                schema_tokens.update(_col_base(table, col))
                phrases.add(" ".join(_col_parts(col)))
                phrases.add(" ".join(_col_base(table, col)))
        tokens = q.split()
        out, i = [], 0
        while i < len(tokens):
            token = tokens[i]
            if token in _NUMBER_WORDS:
                value = _NUMBER_WORDS[token]
                if value >= 20 and i + 1 < len(tokens) and \
                        _NUMBER_WORDS.get(tokens[i + 1], 99) < 10:
                    value += _NUMBER_WORDS[tokens[i + 1]]
                    i += 1
                out.append(str(value))
            elif _singular(token) != token \
                    and _singular(token) in schema_tokens \
                    and token not in ("sales", "status", "business"):
                out.append(_singular(token))
            elif token.endswith("wise") and len(token) > 4 \
                    and token[:-4] in schema_tokens:
                out.extend(["by", token[:-4]])
            elif token in ("wise", "separate", "separately") and out:
                placed = False
                for width in (3, 2, 1):
                    if len(out) >= width and \
                            " ".join(out[-width:]) in phrases:
                        out[-width:-width] = ["by"]
                        placed = True
                        break
                if not placed and token == "wise":
                    out.append(token)
            else:
                out.append(token)
            i += 1
        return " " + " ".join(out) + " "

    def _understanding_result(self, question, tables, joins, grounded,
                              intent, dialect, only_analytic):
        """Compose via the understanding slot parser over a catalog
        rebuilt from the schema prompt (tables/columns/PK/profiled
        values/JOIN lines/grounded values)."""
        try:
            from ocientai.domain.catalog import (Catalog, Column,
                                                 Join, Table)
            from ocientai.services import understanding as svc
            catalog_tables = []
            for table in tables:
                columns = []
                for col in table.columns:
                    values = list(table.values.get(col, []))
                    columns.append(Column(
                        name=col,
                        data_type=table.types.get(col, "TEXT"),
                        is_primary_key=col in table.pk,
                        distinct_values=values))
                catalog_tables.append(Table(name=table.name,
                                            columns=columns))
            for tname, cname, value in grounded:
                for table in catalog_tables:
                    if table.name == tname:
                        column = table.column(cname)
                        if column is not None and value not in \
                                column.distinct_values:
                            column.distinct_values.append(value)
            catalog = Catalog(
                tables=catalog_tables,
                joins=[Join(lt, lc, rt, rc)
                       for lt, lc, rt, rc in joins])
            parsed = svc.understand(question, catalog, [], [])
            if parsed.operation == "clarify_ambiguous":
                return self._clarify(
                    (parsed.ambiguities or
                     ["Could you be more specific?"])[0])
            if only_analytic and parsed.operation != "analytic":
                return None
            if parsed.scope != "in_scope":
                return None
            composed = svc.compose_sql(parsed, catalog, dialect)
            if not composed:
                return None
            sql, chart, explanation = composed
            result_intent = {
                "chart": Intent.CHART, "table": Intent.TABLE,
                "sql_only": Intent.SQL_ONLY}.get(parsed.intent,
                                                 Intent.ANSWER)
            if intent is Intent.SQL_ONLY:
                result_intent = Intent.SQL_ONLY
            chart_spec = ChartSpec(chart[0], chart[1], chart[2],
                                   explanation) if chart and \
                self._chart_sane(chart[0], chart[1], chart[2]) else None
            if intent is Intent.CHART and chart_spec is None:
                dims = (parsed.detail or {}).get("dims") or []
                measures = (parsed.detail or {}).get("measures") or []
                if dims and measures:
                    chart_type = next(
                        (t for t in ("pie", "bar", "line")
                         if re.search(rf"\b{t}\b",
                                      question.lower())), "bar")
                    x_alias = dims[0].get("alias", "dimension")
                    y_alias = measures[0].get("alias", "value")
                    if self._chart_sane(chart_type, x_alias, y_alias):
                        chart_spec = ChartSpec(
                            chart_type, x_alias, y_alias, explanation)
                        result_intent = Intent.CHART
            if result_intent is Intent.CHART and chart_spec is None:
                result_intent = Intent.ANSWER
            return self._ok(result_intent, sql, explanation,
                            confidence=max(parsed.confidence, 0.85),
                            chart=chart_spec)
        except Exception:
            return None

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _chart_sane(chart_type: str, x: str, y: str) -> bool:
        """A pie needs a categorical dimension on x: never a
        percentage/share measure (single-row percentage answers
        have no dimension, so x=percentage is nonsense), and
        never x == y."""
        if chart_type != "pie":
            return True
        return bool(x) and x != y and not re.search(
            r"(percentage|percent|_pct|share)", x or "")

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
        """Entity table from full/singular name, a table-name token
        (taxi -> nyc_yellow_taxi) or a row/event noun derived from
        a date/distance/duration column base (trips via
        trip_distance, signups via signup_date)."""
        hits = []
        for table in tables:
            forms = [(table.name, 100),
                     (_singular(table.name), 100),
                     (table.name.replace("_", " "), 100),
                     (_singular(table.name).replace("_", " "), 100)]
            for token in table.name.split("_"):
                forms.append((_singular(token), 70))
            for col in table.columns:
                parts = _col_parts(col)
                if _col_kind(table, col) == "date" or parts[-1] in (
                        "distance", "duration"):
                    base = " ".join(_col_base(table, col))
                    if base and len(base) > 2:
                        forms.append((base, 60))
                        forms.append((_plural(base.split()[-1])
                                      if " " not in base else base, 60))
            for form, score in forms:
                idx = q.find(f" {form} ")
                if idx >= 0:
                    hits.append((-score, idx, -len(table.name), table))
                    break
        return min(hits)[3] if hits else None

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
        clauses.extend(MockLlmProvider._slot_filter_clauses(
            q, tables, alias, clauses))
        year_clause = MockLlmProvider._filter_year_clause(q, tables, alias)
        if year_clause is not None:
            clauses.append(year_clause)
        return clauses

    @staticmethod
    def _slot_filter_clauses(q, tables, alias, existing):
        """Unprofiled slot filters derived from column morphology:
        dimension+number (vendor 2), only <value> <dimension>,
        <dimension> <value>, from/in <place>, measure comparisons
        (fare zero / tip is zero / passenger count more than 3),
        and month names.  Skips columns already filtered."""
        clauses = []
        tokens = q.split()
        filtered_cols = set()
        for clause in existing:
            m = re.match(r"(\w+)\.(\w+)", clause)
            if m:
                filtered_cols.add(m.group(2))
        generic = {"the", "a", "an", "by", "per", "for", "in", "from",
                   "only", "where", "and", "or", "total", "average",
                   "count", "how", "many", "show", "list", "top",
                   "chart", "please", "all", "each", "with", "without",
                   "is", "are", "was", "more", "than", "less", "above",
                   "below", "over", "under", "at", "least", "most",
                   "not", "no", "this", "that", "what", "which",
                   "give", "me", "number", "of", "to", "on", "during",
                   "january", "february", "march", "april", "may",
                   "june", "july", "august", "september", "october",
                   "november", "december", "monthly", "weekly",
                   "daily", "yearly", "year", "month", "day", "week"}
        schema_words = set()
        for table in tables:
            schema_words.update(_singular(p)
                                for p in table.name.split("_"))
            for col in table.columns:
                schema_words.update(_col_parts(col))
                schema_words.update(_col_base(table, col))

        def prefix(table):
            return alias.get(table.name, table.name)

        def usable(table):
            return not alias or table.name in alias

        # <entity> <number> is a primary-key filter, never a
        # dimension-base column of that entity (unit 1 = unit_id)
        entity_id_bases = set()
        for table in tables:
            if not usable(table) or not table.pk:
                continue
            for form in {table.name.replace("_", " "),
                         _singular(table.name).replace("_", " ")}:
                m = re.search(r"\b" + re.escape(form)
                              + r"\s+(?:id\s+)?(\d+)\b", q)
                if m and table.pk[0] not in filtered_cols:
                    clauses.append(
                        f"{prefix(table)}.{table.pk[0]} = {m.group(1)}")
                    filtered_cols.add(table.pk[0])
                    entity_id_bases.add((table.name, form))
                    break

        # dimension + number / measure comparisons / zero
        for table in tables:
            if not usable(table):
                continue
            for col in table.columns:
                if col in filtered_cols:
                    continue
                base = " ".join(_col_base(table, col))
                full = " ".join(_col_parts(col))
                for phrase in {full, base}:
                    if not phrase:
                        continue
                    m = re.search(
                        r"\b" + re.escape(phrase) +
                        r"\s+(?:is\s+)?(\d+(?:\.\d+)?)\b", q)
                    if m and _col_kind(table, col) in (
                            "dimension", "id"):
                        clauses.append(
                            f"{prefix(table)}.{col} = {m.group(1)}")
                        filtered_cols.add(col)
                        break
                    if _is_measure(table, col):
                        m = re.search(
                            r"\b" + re.escape(phrase) +
                            r"\s+(?:is\s+)?(more than|greater than|"
                            r"above|over|at least|less than|below|"
                            r"under|at most)\s+(\d+(?:\.\d+)?)\b", q)
                        if m:
                            op = {">": None}
                            symbol = (">=" if m.group(1) == "at least"
                                      else "<=" if m.group(1) == "at most"
                                      else ">" if m.group(1) in (
                                          "more than", "greater than",
                                          "above", "over") else "<")
                            clauses.append(
                                f"{prefix(table)}.{col} {symbol} "
                                f"{m.group(2)}")
                            filtered_cols.add(col)
                            break
                        m = re.search(
                            r"\b" + re.escape(phrase) +
                            r"\s+(?:is\s+)?(zero|positive|negative)\b",
                            q)
                        if m:
                            symbol = {"zero": "= 0", "positive": "> 0",
                                      "negative": "< 0"}[m.group(1)]
                            clauses.append(
                                f"{prefix(table)}.{col} {symbol}")
                            filtered_cols.add(col)
                            break
        # only <value> <dimension> / <dimension> <value> /
        # from|in <place> against a place-like dimension column
        dim_bases = []
        for table in tables:
            if not usable(table):
                continue
            for col in table.columns:
                if _col_kind(table, col) == "dimension":
                    dim_bases.append((table, col,
                                      " ".join(_col_base(table, col))))
        for table, col, base in dim_bases:
            if col in filtered_cols or not base:
                continue
            m = re.search(r"\bonly\s+(\w+)\s+" + re.escape(base) +
                          r"\b", q) or re.search(
                r"\b" + re.escape(base) + r"\s+(\w+)\b", q)
            if m and m.group(1) not in generic \
                    and m.group(1) not in schema_words \
                    and not m.group(1).isdigit():
                value = m.group(1).replace("'", "''")
                clauses.append(
                    f"LOWER({prefix(table)}.{col}) = LOWER('{value}')")
                filtered_cols.add(col)
        place_cols = [(t, c) for t, c, b in dim_bases
                      if _col_parts(c)[-1] in ("city", "town", "place",
                                               "location", "region",
                                               "country", "state")]
        if len(place_cols) == 1:
            table, col = place_cols[0]
            m = re.search(r"\b(?:from|in)\s+(\w+)\b", q)
            if m and col not in filtered_cols \
                    and m.group(1) not in generic \
                    and m.group(1) not in schema_words:
                value = m.group(1).replace("'", "''")
                clauses.append(
                    f"LOWER({prefix(table)}.{col}) = LOWER('{value}')")
        # month name on the entity/first date column
        month = next((name for name in _MONTHS
                      if f" {name} " in q), None)
        if month:
            for table in tables:
                date_col = table.date_col()
                if date_col and usable(table):
                    clauses.append(
                        f"substr(CAST({prefix(table)}.{date_col} "
                        f"AS TEXT), 6, 2) = '{_MONTHS[month]:02d}'")
                    break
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
        """Measure column named by full phrase or base noun
        (fare -> fare_amount, never total_amount; tip, distance,
        passenger, price, quantity).  Dimension/id/type columns
        are never measures; generic suffix words (amount/total)
        only count with entity-table coherence."""
        mentioned = MockLlmProvider._mentioned(q, tables)
        best = None
        for table in tables:
            for col in table.columns:
                if not (_is_measure(table, col)
                        or _exact_numeric_measure(table, col, q)):
                    continue
                full = " ".join(_col_parts(col))
                base = " ".join(_col_base(table, col))
                score = 0
                if f" {full} " in q or f" {full}s " in q:
                    score = 100 + len(full)
                elif base and base != full and (
                        f" {base} " in q or f" {base}s " in q):
                    score = 80 + len(base)
                elif base and " " not in base and len(base) > 2 and \
                        f" {base} " in q:
                    score = 70 + len(base)
                else:
                    for part in _col_parts(col):
                        if part in ("amount", "price", "total", "value",
                                    "cost", "charge", "fee") and \
                                f" {part} " in q and \
                                table is mentioned:
                            score = max(score, 40 + len(part))
                if score and table is mentioned:
                    score += 5
                if score and (best is None or score > best[0]):
                    best = (score, table, col)
        return (best[1], best[2]) if best else None

    def _measure_table(self, q: str, tables: list[_Table]) -> _Table | None:
        """Table holding the money/amount column the question implies."""
        mentioned = self._mentioned(q, tables)
        if mentioned and mentioned.measure_col():
            return mentioned
        if any(w in q for w in _REVENUE_WORDS + ("amount", "value")):
            for hint in ("amount", "revenue", "price", "charge"):
                candidates = [t for t in tables
                              if t.col(hint) is not None]
                if candidates:
                    # Fact table (measure + date) over a bridge table
                    # whose line-level measure would fan out.
                    candidates.sort(key=lambda t: (
                        t.date_col() is None, t is not mentioned))
                    return candidates[0]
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
        per key column for BOTH named tables, never a measure SUM."""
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
        'histogram for <table>') -> pick a sensible column: numeric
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
                        # entity-id-style columns via their prefix.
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
    # Catalog-derived composers for the hard shapes (anti/LEFT joins,
    # both-types self-joins, pairs, distinct-via-join, two-dimension
    # grouping, top-entity-with-filter, HAVING/repeat, dimension joins,
    # monthly windows, top-per-group, buckets, cohorts/rates).
    # Every table, column, join and literal below is resolved from the
    # schema prompt (tables/columns/profiled values/JOIN lines/grounded
    # values); no sample-schema name or value appears in this logic, so
    # the same shapes compose on any connected catalog.  A shape whose
    # slots cannot be grounded returns None and falls through.
    def _complex(self, q, tables, joins, grounded, intent):
        ctx = SimpleNamespace(
            q=q, tables=tables, joins=joins, grounded=grounded,
            intent=intent,
            table_intent=Intent.TABLE if intent is Intent.ANSWER else intent,
            by_name={t.name: t for t in tables})
        ctx.mentioned = self._cx_mentioned(ctx)
        ctx.hits = self._cx_hits(ctx)
        return (self._cx_never(ctx)
                or self._cx_join_criteria(ctx)
                or self._cx_dimension_joins(ctx)
                or self._cx_having(ctx)
                or self._cx_monthly(ctx)
                or self._cx_top_per_group(ctx)
                or self._cx_buckets(ctx)
                or self._cx_cohort_rates(ctx))

    # ---- catalog slot resolvers -------------------------------------
    @staticmethod
    def _cx_mentioned(ctx):
        """Tables named in the question, in mention order.

        Matches name / singular / plural / spaced spellings plus verb
        stems of a one-word table name (rented -> rentals)."""
        found = []
        tokens = [(m.start(), m.group()) for m in
                  re.finditer(r"[a-z0-9_]+", ctx.q)]
        for table in ctx.tables:
            forms = {table.name, _singular(table.name),
                     _singular(table.name) + "s",
                     table.name.replace("_", " "),
                     _singular(table.name).replace("_", " ")}
            pos = min((ctx.q.find(f" {form} ") for form in forms
                       if f" {form} " in ctx.q), default=None)
            if pos is None and "_" not in table.name:
                stem = _singular(table.name)
                pos = next((p for p, tok in tokens
                            if tok in (stem + "ed", stem + "d",
                                       stem + "ing")), None)
            if pos is not None:
                found.append((pos, table))
        return [t for _p, t in sorted(found, key=lambda x: x[0])]

    @staticmethod
    def _cx_key(table):
        if getattr(table, "pk", None):
            return table.pk[0]
        candidate = _singular(table.name) + "_id"
        if candidate in table.columns:
            return candidate
        return next((c for c in table.columns if c.endswith("_id")),
                    table.columns[0] if table.columns else None)

    @staticmethod
    def _cx_neighbors(ctx, table):
        out = []
        for lt, lc, rt, rc in ctx.joins:
            if lt == table.name and rt in ctx.by_name:
                out.append((ctx.by_name[rt], lc, rc))
            elif rt == table.name and lt in ctx.by_name:
                out.append((ctx.by_name[lt], rc, lc))
        return out

    def _cx_steps(self, ctx, starts, goal):
        """BFS join steps from any start table to goal table name."""
        if goal in starts:
            return []
        parent, queue = {}, list(starts)
        seen = set(starts)
        while queue:
            node = queue.pop(0)
            table = ctx.by_name.get(node)
            if table is None:
                continue
            for nxt, my_col, their_col in self._cx_neighbors(ctx, table):
                if nxt.name in seen:
                    continue
                seen.add(nxt.name)
                parent[nxt.name] = (node, my_col, their_col)
                if nxt.name == goal:
                    steps, cur = [], goal
                    while cur in parent:
                        prev, fcol, tcol = parent[cur]
                        steps.append((prev, fcol, cur, tcol))
                        cur = prev
                    return steps[::-1]
                queue.append(nxt.name)
        return None

    def _cx_tree(self, ctx, base, targets, left=False, on_hits=()):
        """FROM/JOIN sql from base (alias e) reaching every target.

        Returns (from_sql, {table_name: alias}) or None if a target is
        unreachable through the catalog joins.  on_hits are value hits
        placed in the ON clause of their table's join (LEFT JOIN
        semantics: the filter must not drop base rows)."""
        aliases = {base.name: "e"}
        sql = f"{base.name} e"
        for target in targets:
            if target is None or target.name in aliases:
                continue
            steps = self._cx_steps(ctx, set(aliases), target.name)
            if steps is None:
                return None
            for frm, fcol, to, tcol in steps:
                alias = f"j{len(aliases)}"
                aliases[to] = alias
                cond = f"{aliases[frm]}.{fcol} = {alias}.{tcol}"
                for hit in on_hits:
                    if hit["table"].name == to:
                        cond += (f" AND {alias}.{hit['col']} = "
                                 f"'{self._cx_escape(hit['value'])}'")
                joiner = "LEFT JOIN" if left else "JOIN"
                sql += f" {joiner} {to} {alias} ON {cond}"
        return sql, aliases

    @staticmethod
    def _cx_escape(value):
        return str(value).replace("'", "''")

    def _cx_exists(self, ctx, entity, targets, hits, negate=True):
        """Correlated [NOT] EXISTS from entity (alias e) to targets."""
        aliases, from_sql, conds = {entity.name: "e"}, "", []
        for target in targets:
            if target is None or target.name in aliases:
                continue
            steps = self._cx_steps(ctx, set(aliases), target.name)
            if steps is None:
                return None
            for frm, fcol, to, tcol in steps:
                alias = f"j{len(aliases)}"
                aliases[to] = alias
                cond = f"{aliases[frm]}.{fcol} = {alias}.{tcol}"
                if not from_sql:
                    from_sql, conds = f"{to} {alias}", [cond]
                else:
                    from_sql += f" JOIN {to} {alias} ON {cond}"
        if not from_sql:
            return None
        for hit in hits:
            if hit["table"].name in aliases \
                    and hit["table"].name != entity.name:
                conds.append(f"{aliases[hit['table'].name]}.{hit['col']} "
                             f"= '{self._cx_escape(hit['value'])}'")
        keyword = "NOT EXISTS" if negate else "EXISTS"
        return (f"{keyword} (SELECT 1 FROM {from_sql} "
                f"WHERE {' AND '.join(conds)})")

    @staticmethod
    def _cx_value_matches(value, token):
        """Question token vs profiled value, morphology-aware:
        viewed->view, purchased->purchase, refund->refunded,
        cancellation->cancelled, refund->refunded (shared stems)."""
        if token == value:
            return True
        variants = {value + s for s in ("s", "es", "ed", "d", "ing")}
        if value.endswith("e"):
            variants.add(value[:-1] + "ing")
        if token in variants:
            return True
        if len(token) >= 4 and value.startswith(token):
            suffix = value[len(token):]
            if suffix in ("ed", "d", "ing", "es", "s") \
                    or suffix == token[-1] + "ed":
                return True
        common = 0
        for a, b in zip(value, token):
            if a != b:
                break
            common += 1
        return common >= 7 and min(len(value), len(token)) >= 8

    def _cx_hits(self, ctx):
        """Grounded/profiled values actually named in the question."""
        candidates, seen = [], set()
        for table_name, col, value in self._filter_candidates(
                ctx.tables, ctx.grounded):
            key = (table_name, col, str(value).lower())
            if key not in seen and table_name in ctx.by_name:
                seen.add(key)
                candidates.append((ctx.by_name[table_name], col, value))
        tokens = [(m.start(), m.group()) for m in
                   re.finditer(r"[a-z0-9]+", ctx.q)]
        hits = []
        for table, col, value in candidates:
            text = str(value).lower()
            if len(text) < 3 or re.fullmatch(r"[\d.]+", text) \
                    or col.endswith("_name"):
                continue
            pos = None
            if " " in text:
                match = re.search(r"\b" + re.escape(text) + r"\b", ctx.q)
                pos = match.start() if match else None
            else:
                pos = next((p for p, tok in tokens
                            if self._cx_value_matches(text, tok)), None)
            if pos is None:
                continue
            before = [tok for p, tok in tokens if p < pos][-3:]
            hits.append({"table": table, "col": col, "value": value,
                         "pos": pos,
                         "never": "never" in before,
                         "negated": self._filter_negated(ctx.q, pos)})
        return sorted(hits, key=lambda h: h["pos"])

    def _cx_pick_hits(self, ctx, anchor=None, hits=None):
        """One hit per named value: prefer mentioned table/column and
        the table closest to the anchor through the joins."""
        groups = {}
        for hit in (ctx.hits if hits is None else hits):
            groups.setdefault(str(hit["value"]).lower(), []).append(hit)
        picked = []
        for group in groups.values():
            def score(hit):
                dist = 99
                if anchor is not None:
                    path = self._join_path(ctx.joins, anchor.name,
                                           hit["table"].name)
                    dist = len(path) if path is not None else 99
                col_named = any(
                    f" {part} " in ctx.q or f" {part}s " in ctx.q
                    for part in hit["col"].split("_") if len(part) > 2)
                return (hit["table"] in ctx.mentioned, col_named, -dist)
            picked.append(max(group, key=score))
        return sorted(picked, key=lambda h: h["pos"])

    def _cx_hit_clauses(self, hits, aliases):
        clauses = []
        for hit in hits:
            alias = aliases.get(hit["table"].name)
            if alias is None:
                continue
            op = "<>" if hit["negated"] and not hit["never"] else "="
            clause = (f"{alias}.{hit['col']} {op} "
                      f"'{self._cx_escape(hit['value'])}'")
            if clause not in clauses:
                clauses.append(clause)
        return clauses

    @staticmethod
    def _cx_is_dimension(table, col):
        return _col_kind(table, col) in ("dimension", "id")

    def _cx_dimension(self, ctx, phrase):
        """Resolve a dimension phrase (bare, table-qualified, or
        plural) to (table, column)."""
        words = [w for w in phrase.split() if w not in ("the", "a")]
        if not words:
            return None
        qualified = None
        if len(words) >= 2:
            qualified = next(
                (t for t in ctx.tables
                 if words[0] in (t.name, _singular(t.name))), None)
        candidates = []
        for table in ctx.tables:
            for col in table.columns:
                if not self._cx_is_dimension(table, col):
                    continue
                parts = col.split("_")
                exact = col == "_".join(words) \
                    or " ".join(_col_parts(col)) == " ".join(words) \
                    or " ".join(_col_base(table, col)) == " ".join(words)
                tail = _singular(words[-1]) in _col_base(table, col) \
                    and len(words[-1]) > 2
                if qualified is not None and table is not qualified:
                    continue
                if exact or tail:
                    candidates.append((
                        exact, col in table.values,
                        table in ctx.mentioned, table, col))
        if not candidates:
            return None
        best = max(candidates, key=lambda c: c[:3])
        return best[3], best[4]

    def _cx_dimension_phrase(self, ctx, phrase):
        """Dimension from a captured by-phrase that may carry a trailing
        word ('<dim> for ...'): try the full phrase, then each word.
        Returns (table, column, used_phrase) or None."""
        words = phrase.split()
        for candidate in (" ".join(words), words[0], words[-1]):
            dim = self._cx_dimension(ctx, candidate)
            if dim:
                return dim[0], dim[1], candidate
        return None

    def _cx_dimensions_named(self, ctx):
        """Dimension columns named in the question, in mention order."""
        found = []
        for table in ctx.tables:
            for col in table.columns:
                if not self._cx_is_dimension(table, col):
                    continue
                phrase = " ".join(_col_parts(col))
                base = " ".join(_col_base(table, col))
                tail = _singular(col.split("_")[-1])
                pos = ctx.q.find(f" {phrase} ")
                if pos < 0 and base and base != phrase:
                    pos = min((ctx.q.find(f" {form} ") for form in
                               (base, base + "s")
                               if f" {form} " in ctx.q), default=-1)
                if pos < 0 and tail not in ("type", "value", "date",
                                            "id") \
                        and len(tail) > 2:
                    pos = min((ctx.q.find(f" {form} ") for form in
                               (tail, tail + "s", col.split("_")[-1])
                               if f" {form} " in ctx.q), default=-1)
                if pos >= 0:
                    found.append((pos, table, col))
        found.sort(key=lambda x: x[0])
        return found

    def _cx_explicit_measure(self, ctx):
        """Numeric column literally named in the question, as
        (table, column) or None."""
        best = None
        for table in ctx.tables:
            for col in table.columns:
                if not (_is_measure(table, col)
                        or _exact_numeric_measure(table, col, ctx.q)):
                    continue
                phrase = " ".join(_col_parts(col))
                base = " ".join(_col_base(table, col))
                score = 0
                if f" {phrase} " in ctx.q or f" {phrase}s " in ctx.q:
                    score = 100 + len(phrase)
                elif base and (f" {base} " in ctx.q
                               or f" {base}s " in ctx.q):
                    score = 80 + len(base)
                else:
                    for part in _col_parts(col):
                        if part in ("total", "value", "id", "amount",
                                    "price", "charge", "fee"):
                            if table in ctx.mentioned and \
                                    f" {part} " in ctx.q:
                                score = max(score, 30 + len(part))
                            continue
                        if len(part) < 3:
                            continue
                        if f" {part} " in ctx.q or f" {part}s " in ctx.q \
                                or f" {_singular(part)} " in ctx.q:
                            score = max(score, 50 + len(part))
                if score and table in ctx.mentioned:
                    score += 10
                if score and (best is None or score > best[0]):
                    best = (score, table, col)
        return (best[1], best[2]) if best else None

    def _cx_measure(self, ctx, anchor, filter_tables=(),
                    entity_anchor=False):
        """Measure (table, column) for revenue/spending/explicit asks.

        Explicitly named numeric column wins; otherwise the nearest
        money column reachable from the anchor (and from every filter
        table), skipping the entity's own price-like column when the
        anchor is the ranked/grouped entity."""
        explicit = self._cx_explicit_measure(ctx)
        if explicit and (anchor is None or self._join_path(
                ctx.joins, anchor.name, explicit[0].name) is not None):
            return explicit
        if not any(w in ctx.q for w in _REVENUE_WORDS
                   + ("amount", "value", "price", "charge", "sold")):
            return None
        candidates = []
        for table in ctx.tables:
            col = table.measure_col()
            if not col:
                continue
            if anchor is not None:
                path = self._join_path(ctx.joins, anchor.name, table.name)
                if path is None:
                    continue
                dist = len(path)
            else:
                dist = 0
            if any(self._join_path(ctx.joins, table.name, f.name) is None
                   for f in filter_tables):
                continue
            candidates.append((dist, table, col))
        if entity_anchor and anchor is not None \
                and anchor.col("name", "title"):
            # Ranked/grouped entity: its own price-like column is not
            # the joined revenue measure (top entity by revenue).
            others = [c for c in candidates if c[1] is not anchor]
            if others:
                candidates = others
        if not candidates:
            return None
        candidates.sort(key=lambda c: (
            c[0], c[1].date_col() is None,
            c[1] not in ctx.mentioned,
            -len(self._cx_neighbors(ctx, c[1]))))
        return candidates[0][1], candidates[0][2]

    def _cx_entity(self, ctx):
        """First mentioned table carrying a label (the subject entity),
        else the first mentioned table."""
        for table in ctx.mentioned:
            if table.col("name", "title"):
                return table
        return ctx.mentioned[0] if ctx.mentioned else None

    def _cx_related(self, ctx, entity, hits):
        """Related table(s) for an entity: filter-hit tables and other
        mentioned tables, else the most fact-like join neighbour."""
        targets = []
        for hit in hits:
            if hit["table"] is not entity \
                    and hit["table"] not in targets:
                targets.append(hit["table"])
        for table in ctx.mentioned:
            if table is not entity and table not in targets \
                    and self._join_path(ctx.joins, entity.name,
                                        table.name):
                targets.append(table)
        if not targets:
            neighbours = [t for t, _a, _b in
                          self._cx_neighbors(ctx, entity)]
            if neighbours:
                neighbours.sort(key=lambda t: (
                    t.measure_col() is None, t.date_col() is None,
                    -len(self._cx_neighbors(ctx, t))))
                targets = neighbours[:1]
        return targets

    # ---- anti-join / exists / LEFT JOIN ------------------------------
    def _cx_never(self, ctx):
        q = ctx.q
        if "double count" in q:
            return None  # 'without double counting' is not an anti-join
        if "including" in q:
            return self._cx_left_join(ctx)
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        # exists + anti-exists: two values of one related column, the
        # second under a negation (viewed but never purchased).
        by_col = {}
        for hit in hits:
            if hit["table"] is not entity:
                by_col.setdefault((hit["table"].name, hit["col"]),
                                  []).append(hit)
        for group in by_col.values():
            neg = [h for h in group if h["never"] or h["negated"]]
            pos = [h for h in group if h not in neg]
            if pos and neg and ("never" in q or "not" in q):
                return self._cx_exists_pair(ctx, entity, pos[0], neg[0])
        if not re.search(r"\bnever\b|\bwith no\b|\bhave no\b|"
                         r"\bhas no\b|\bwithout\b|"
                         r"\bno \w+ (?:at all|yet)\b", q):
            return None
        targets = self._cx_related(ctx, entity, hits)
        exists = self._cx_exists(ctx, entity, targets, hits)
        if exists is None:
            return None
        own = [h for h in hits if h["table"] is entity]
        where = self._cx_hit_clauses(own, {entity.name: "e"}) + [exists]
        label = entity.label_col()
        if any(w in q for w in ("how many", "count", "number of")):
            sql = (f"SELECT COUNT(*) AS total FROM {entity.name} e "
                   f"WHERE {' AND '.join(where)}")
            return self._ok(ctx.intent, sql,
                            f"{entity.name} with no related "
                            f"{', '.join(t.name for t in targets)} rows "
                            f"(anti-join).", 0.94)
        sql = (f"SELECT e.{label} FROM {entity.name} e "
               f"WHERE {' AND '.join(where)}")
        return self._ok(ctx.table_intent, sql,
                        f"{entity.name} with no related "
                        f"{', '.join(t.name for t in targets)} rows "
                        f"(anti-join).", 0.94)

    def _cx_exists_pair(self, ctx, entity, pos_hit, neg_hit):
        target = pos_hit["table"]
        pos = self._cx_exists(ctx, entity, [target], [pos_hit],
                              negate=False)
        neg = self._cx_exists(ctx, entity, [target], [neg_hit])
        if pos is None or neg is None:
            return None
        label = entity.label_col()
        if any(w in ctx.q for w in ("how many", "count", "number of")):
            sql = (f"SELECT COUNT(*) AS total FROM {entity.name} e "
                   f"WHERE {pos} AND {neg}")
            return self._ok(ctx.intent, sql,
                            f"{entity.name} with {pos_hit['value']} but "
                            f"no {neg_hit['value']} {target.name} "
                            f"(exists + anti-join).", 0.94)
        sql = (f"SELECT e.{label} FROM {entity.name} e "
               f"WHERE {pos} AND {neg}")
        return self._ok(ctx.table_intent, sql,
                        f"{entity.name} with {pos_hit['value']} but no "
                        f"{neg_hit['value']} {target.name} "
                        f"(exists + anti-join).", 0.94)

    def _cx_left_join(self, ctx):
        """Every entity including those with no related rows: LEFT JOIN
        with value filters in ON, count or summed measure per entity."""
        q = ctx.q
        if not re.search(r"\b(no|never|zero|all|every)\b", q):
            return None
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        targets = self._cx_related(ctx, entity, hits)
        explicit = self._cx_explicit_measure(ctx)
        if explicit and explicit[0] is not entity \
                and explicit[0] not in targets:
            targets.append(explicit[0])
        built = self._cx_tree(ctx, entity, targets, left=True,
                              on_hits=hits)
        if built is None or len(built[1]) < 2:
            return None
        from_sql, aliases = built
        key, label = self._cx_key(entity), entity.label_col()
        if explicit and explicit[0].name in aliases \
                and explicit[0] is not entity:
            agg = (f"COALESCE(SUM({aliases[explicit[0].name]}."
                   f"{explicit[1]}),0)")
            alias = f"total_{explicit[1]}"
        else:
            related = targets[0]
            agg = f"COUNT({aliases[related.name]}.{self._cx_key(related)})"
            value = next((str(h["value"]) for h in hits
                          if h["table"] is related), None)
            alias = (f"{re.sub(r'[^a-z0-9]+', '_', value.lower())}_"
                     f"{related.name}") if value else f"{related.name}_count"
        own = [h for h in hits if h["table"] is entity]
        where = self._where(self._cx_hit_clauses(own, aliases))
        sql = (f"SELECT e.{label}, {agg} AS {alias} FROM {from_sql}{where} "
               f"GROUP BY e.{key}, e.{label}")
        return self._ok(ctx.table_intent, sql,
                        f"All {entity.name}, LEFT JOIN keeps those with "
                        f"no matching related rows.", 0.94)

    # ---- both-types / pairs / distinct / nested average --------------
    def _cx_join_criteria(self, ctx):
        return (self._cx_both_types(ctx)
                or self._cx_pairs(ctx)
                or self._cx_no_double_count(ctx)
                or self._cx_distinct_entities(ctx)
                or self._cx_nested_average(ctx))

    def _cx_both_types(self, ctx):
        """Entities having both values of one related column
        (both values of one related column): self-join the related table
        on its foreign key to the entity."""
        if " both " not in ctx.q:
            return None
        entity = self._cx_entity(ctx)
        hits = self._cx_pick_hits(ctx, anchor=entity)
        by_col = {}
        for hit in hits:
            by_col.setdefault((hit["table"].name, hit["col"]),
                              []).append(hit)
        for (table_name, col), group in by_col.items():
            if len(group) < 2:
                continue
            table = ctx.by_name[table_name]
            fk = None
            if entity is not None and entity is not table:
                path = self._join_path(ctx.joins, table.name, entity.name)
                fk = path[0][1] if path else None
            if fk is None:
                fk = next((c for c in table.columns
                           if c.endswith("_id")
                           and c != self._cx_key(table)), None)
            if fk is None:
                continue
            joins_sql, conds = f"{table.name} a", []
            for i, hit in enumerate(group):
                alias = chr(ord("a") + i)
                if i:
                    joins_sql += (f" JOIN {table.name} {alias} "
                                  f"ON {alias}.{fk} = a.{fk}")
                conds.append(f"{alias}.{col} = "
                             f"'{self._cx_escape(hit['value'])}'")
            values = " and ".join(str(h["value"]) for h in group)
            if entity is not None and entity is not table and not any(
                    w in ctx.q for w in ("how many", "count", "number")):
                label = entity.label_col()
                sql = (f"SELECT e.{label} FROM {entity.name} e JOIN "
                       f"{joins_sql.replace(f'{table.name} a', f'{table.name} a ON a.{fk} = e.{self._cx_key(entity)}', 1)} "
                       f"WHERE {' AND '.join(conds)}")
                return self._ok(ctx.table_intent, sql,
                                f"{entity.name} with both {values} "
                                f"{table.name} (self-join).", 0.94)
            sql = (f"SELECT COUNT(DISTINCT a.{fk}) AS total FROM "
                   f"{joins_sql} WHERE {' AND '.join(conds)}")
            return self._ok(ctx.intent, sql,
                            f"Distinct entities with both {values} "
                            f"{table.name} (self-join).", 0.94)
        return None

    def _cx_pairs(self, ctx):
        """Pairs of entities sharing the same dimension value."""
        if not re.search(r"\bpairs?\b", ctx.q) or "same" not in ctx.q:
            return None
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        named = [(t, c) for _p, t, c in
                 self._cx_dimensions_named(ctx) if t is entity]
        dim = next(((t, c) for t, c in named
                    if _col_kind(t, c) == "dimension"), None) \
            or (named[0] if named else None)
        if dim is None:
            return None
        _table, col = dim
        key, label = self._cx_key(entity), entity.label_col()
        join = (f"FROM {entity.name} a JOIN {entity.name} b "
                f"ON b.{col} = a.{col} AND b.{key} > a.{key}")
        if any(w in ctx.q for w in ("list", "show", "which")):
            sql = f"SELECT a.{label}, b.{label} {join}"
            return self._ok(ctx.table_intent, sql,
                            f"{entity.name} pairs sharing the same "
                            f"{col} (self-join).", 0.94)
        return self._ok(ctx.intent,
                        f"SELECT COUNT(*) AS total {join}",
                        f"{entity.name} pairs sharing the same {col} "
                        f"(self-join).", 0.94)

    def _cx_no_double_count(self, ctx):
        """Measure on a base table restricted to rows containing a
        far-side value, via IN-subquery so join fan-out cannot
        double-count the base measure."""
        if "double count" not in ctx.q:
            return None
        hits = self._cx_pick_hits(ctx)
        base = next((t for t in ctx.mentioned if t.measure_col()), None)
        if base is None:
            measure = self._cx_measure(ctx, None)
            base = measure[0] if measure else None
        if base is None:
            return None
        far = [h for h in hits if h["table"] is not base]
        if not far:
            return None
        far_table = far[0]["table"]
        steps = self._cx_steps(ctx, {base.name}, far_table.name)
        if not steps:
            return None
        aliases, from_sql, conds = {base.name: "e"}, "", []
        for frm, fcol, to, tcol in steps:
            alias = f"j{len(aliases)}"
            aliases[to] = alias
            cond = f"{aliases[frm]}.{fcol} = {alias}.{tcol}"
            if not from_sql:
                from_sql, first = f"{to} {alias}", (alias, tcol, fcol)
            else:
                from_sql += f" JOIN {to} {alias} ON {cond}"
        far_conds = self._cx_hit_clauses(far, aliases)
        sub = (f"SELECT {first[0]}.{first[1]} FROM {from_sql}"
               f"{self._where(far_conds)}")
        measure = self._cx_measure(ctx, base)
        agg = f"SUM({measure[1]})" if measure and measure[0] is base \
            else "COUNT(*)"
        own = self._cx_hit_clauses(
            [h for h in hits if h["table"] is base], {base.name: base.name})
        own = [c.replace(f"{base.name}.", "", 1) for c in own]
        where = own + [f"{first[2]} IN ({sub})"]
        sql = (f"SELECT {agg} AS total FROM {base.name} "
               f"WHERE {' AND '.join(where)}")
        return self._ok(ctx.intent, sql,
                        "IN-subquery avoids join fan-out double "
                        "counting.", 0.94)

    def _cx_distinct_entities(self, ctx):
        """Distinct entities reached through a join with value filters
        (distinct entities filtered by a far-side value)."""
        q = ctx.q
        if not re.search(r"\b(distinct|unique|different)\b", q):
            return None
        if "values" in q or re.search(r"\bby (month|year|day)\b", q) \
                or "monthly" in q:
            return None
        entity = self._cx_entity(ctx)
        hits = self._cx_pick_hits(ctx, anchor=entity)
        if entity is None and hits:
            # 'distinct buyers who bought <value>': the entity is the
            # labelled table at the far end of the join path from the
            # filtered table.
            far = hits[-1]["table"]
            candidates = []
            for table in ctx.tables:
                if table is far or not table.col("name", "title"):
                    continue
                path = self._join_path(ctx.joins, far.name, table.name)
                if path:
                    candidates.append((len(path), table))
            if candidates:
                entity = max(candidates, key=lambda c: c[0])[1]
        if entity is None:
            return None
        targets = self._cx_related(ctx, entity, hits)
        if not targets or not (hits or re.search(
                r"\b(bought|purchased|ordered|placed|rented|booked|"
                r"visited|attended)\b", q)):
            return None
        built = self._cx_tree(ctx, entity, targets)
        if built is None:
            return None
        from_sql, aliases = built
        where = self._where(self._cx_hit_clauses(hits, aliases))
        sql = (f"SELECT COUNT(DISTINCT e.{self._cx_key(entity)}) AS total "
               f"FROM {from_sql}{where}")
        return self._ok(ctx.intent, sql,
                        f"Distinct {entity.name} across the join to "
                        f"{', '.join(t.name for t in targets)}.", 0.94)

    def _cx_nested_average(self, ctx):
        """Average per-entity rows/measure grouped by a dimension
        (average child rows/measure per parent by dimension): aggregate
        table per parent first, then average by dimension."""
        match = re.search(r"\baverage\b.*\bper (\w+)\b.*\bby (\w+(?: \w+)?)",
                          ctx.q)
        if not match:
            return None
        parent = next((t for t in ctx.tables
                       if match.group(1) in (t.name, _singular(t.name))),
                      None)
        found = self._cx_dimension_phrase(ctx, match.group(2))
        dim = (found[0], found[1]) if found else None
        if parent is None or dim is None:
            return None
        explicit = self._cx_explicit_measure(ctx)
        child = explicit[0] if explicit and explicit[0] is not parent \
            else None
        if child is None:
            neighbours = [t for t, _a, _b in
                          self._cx_neighbors(ctx, parent)
                          if t is not dim[0]]
            neighbours.sort(key=lambda t: (
                -len(self._cx_neighbors(ctx, t)), t.measure_col() is None))
            child = neighbours[0] if neighbours else None
        if child is None:
            return None
        path = self._join_path(ctx.joins, child.name, parent.name)
        if not path:
            return None
        fk = path[0][1]
        inner_agg = f"SUM({explicit[1]})" if explicit \
            and explicit[0] is child else "COUNT(*)"
        built = self._cx_tree(ctx, parent, [dim[0]])
        if built is None:
            return None
        from_sql, aliases = built
        dim_expr = f"{aliases[dim[0].name]}.{dim[1]}"
        sql = (f"SELECT {dim_expr} AS {dim[1]}, AVG(x.v) AS average FROM "
               f"{from_sql} JOIN (SELECT {fk}, {inner_agg} AS v FROM "
               f"{child.name} GROUP BY {fk}) x "
               f"ON x.{fk} = e.{self._cx_key(parent)} GROUP BY {dim_expr}")
        return self._ok(ctx.intent, sql,
                        f"Nested aggregate: per-{_singular(parent.name)} "
                        f"first, then average by {dim[1]}.", 0.94)

    # ---- dimension joins / two-dimension / top-with-filter -----------
    def _cx_dimension_joins(self, ctx):
        return (self._cx_two_dimensions(ctx)
                or self._cx_top_filtered(ctx)
                or self._cx_dimension_join(ctx))

    def _cx_grouped_join(self, ctx, dims, base, measure, hits):
        """Shared grouped-join composer: base measure/count table joined
        to dimension and filter tables, grouped by the dimensions."""
        targets = [t for t, _c in dims] + [h["table"] for h in hits]
        built = self._cx_tree(ctx, base, targets)
        if built is None:
            return None
        from_sql, aliases = built
        dim_exprs = [f"{aliases[t.name]}.{c}" for t, c in dims]
        wants_avg = bool(re.search(r"\b(average|avg|mean)\b", ctx.q))
        if measure:
            func = "AVG" if wants_avg else "SUM"
            agg = f"{func}({aliases[measure[0].name]}.{measure[1]})"
            alias = "average" if wants_avg else "total"
        else:
            agg, alias = "COUNT(*)", "count"
        select = ", ".join(
            [f"{expr} AS {col}" for expr, (_t, col)
             in zip(dim_exprs, dims)] + [f"{agg} AS {alias}"])
        where = self._where(self._cx_hit_clauses(hits, aliases))
        return (f"SELECT {select} FROM {from_sql}{where} "
                f"GROUP BY {', '.join(dim_exprs)}")

    def _cx_two_dimensions(self, ctx):
        match = re.search(
            r"\bby ((?:\w+ )?\w+) and (?:by )?((?:\w+ )?\w+)", ctx.q)
        if not match:
            return None
        dims = [self._cx_dimension_phrase(ctx, match.group(1)),
                self._cx_dimension_phrase(ctx, match.group(2))]
        dims = [(d[0], d[1]) if d else None for d in dims]
        if not all(dims) or dims[0] == dims[1]:
            return None
        hits = self._cx_pick_hits(ctx, anchor=dims[0][0])
        measure = self._cx_measure(
            ctx, dims[0][0], filter_tables=[h["table"] for h in hits]
            + [dims[1][0]])
        if measure:
            base = measure[0]
        else:
            base = next((t for t in ctx.mentioned
                         if t.date_col() or t.measure_col()), dims[1][0])
        sql = self._cx_grouped_join(ctx, dims, base, measure, hits)
        if sql is None:
            return None
        return self._ok(ctx.intent, sql,
                        f"Two-dimension grouping by {dims[0][1]} and "
                        f"{dims[1][1]} via catalog joins.", 0.94)

    def _cx_top_filtered(self, ctx):
        """Top N entities by a joined measure with value filters
        (top entities by joined measure, filtered by grounded values)."""
        match = re.search(r"\btop (\d+)\b", ctx.q)
        if not match or "rank" in ctx.q or " each " in ctx.q:
            return None
        after = ctx.q[match.end():]
        entity = next((t for t in ctx.mentioned
                       if re.match(rf"\s+({t.name}|{_singular(t.name)})\b",
                                   after)), None) or self._cx_entity(ctx)
        if entity is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        explicit = self._cx_explicit_measure(ctx)
        if not hits and not (explicit and explicit[0] is not entity):
            return None  # plain top-N is the generic handler's shape
        measure = self._cx_measure(
            ctx, entity, filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        wants_count = bool(re.search(
            r"\b(most|number of|count of)\b", ctx.q)) and not measure
        if measure is None and not wants_count:
            return None
        targets = ([measure[0]] if measure else []) \
            + [h["table"] for h in hits]
        built = self._cx_tree(ctx, entity, targets)
        if built is None:
            return None
        from_sql, aliases = built
        agg = f"SUM({aliases[measure[0].name]}.{measure[1]})" \
            if measure else "COUNT(*)"
        key, label = self._cx_key(entity), entity.label_col()
        where = self._where(self._cx_hit_clauses(hits, aliases))
        sql = (f"SELECT e.{label}, {agg} AS total FROM {from_sql}{where} "
               f"GROUP BY e.{key}, e.{label} ORDER BY total DESC "
               f"LIMIT {match.group(1)}")
        return self._ok(ctx.table_intent, sql,
                        f"Top {entity.name} by joined "
                        f"{measure[1] if measure else 'count'}"
                        f"{' with value filters' if hits else ''}.", 0.94)

    def _cx_dimension_join(self, ctx):
        """Single-dimension grouping where the dimension, measure and
        filters live on different joined tables (revenue by product
        dimension for entities in a named place)."""
        q = ctx.q
        if any(w in q for w in ("share", "percentage", " rate", "top ",
                                "bucket", "tier", "monthly", "never")) \
                or re.search(r"\b(more than|above|over) [\d,]+", q):
            return None
        match = re.search(r"\bby ((?:\w+ )?\w+)", q)
        if not match:
            return None
        found = self._cx_dimension_phrase(ctx, match.group(1))
        if found is None:
            return None
        dim = (found[0], found[1])
        hits = self._cx_pick_hits(ctx, anchor=dim[0])
        measure = self._cx_measure(
            ctx, dim[0], filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        explicit = self._cx_explicit_measure(ctx)
        qualified = len(found[2].split()) >= 2
        third_table = any(h["table"] not in (dim[0],)
                          and (measure is None
                               or h["table"] is not measure[0])
                          for h in hits)
        if not (qualified or third_table
                or (explicit and explicit[0] is not dim[0])):
            return None  # plain grouped handler owns the simple shape
        if measure:
            base = measure[0]
        else:
            base = next((t for t in ctx.mentioned
                         if t is not dim[0]
                         and (t.date_col() or t.measure_col())), dim[0])
        sql = self._cx_grouped_join(ctx, [dim], base, measure, hits)
        if sql is None:
            return None
        return self._ok(ctx.intent, sql,
                        f"{dim[1]} totals via catalog joins from "
                        f"{base.name}.", 0.94)

    # ---- HAVING threshold / repeat entity ----------------------------
    def _cx_having(self, ctx):
        return self._cx_repeat(ctx) or self._cx_having_threshold(ctx)

    def _cx_repeat(self, ctx):
        """Repeat entities: related-row count above one (or a stated
        threshold), listed or counted."""
        q = ctx.q
        threshold = re.search(r"\bmore than ([\d,]+)\b", q)
        if not (re.search(r"\brepeat\b", q)
                or re.search(r"\bmore than once\b|\bat least twice\b", q)):
            return None
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        targets = self._cx_related(ctx, entity, hits)
        if not targets:
            return None
        built = self._cx_tree(ctx, entity, targets)
        if built is None:
            return None
        from_sql, aliases = built
        limit = int(threshold.group(1).replace(",", "")) \
            if threshold else 1
        key, label = self._cx_key(entity), entity.label_col()
        where = self._where(self._cx_hit_clauses(hits, aliases))
        grouped = (f"SELECT e.{key} FROM {from_sql}{where} "
                   f"GROUP BY e.{key} HAVING COUNT(*) > {limit}")
        if any(w in q for w in ("how many", "count", "number of")):
            return self._ok(ctx.intent,
                            f"SELECT COUNT(*) AS total FROM ({grouped}) "
                            f"oa_repeat",
                            f"Repeat {entity.name} via HAVING subquery.",
                            0.94)
        sql = (f"SELECT e.{label}, COUNT(*) AS count FROM {from_sql}"
               f"{where} GROUP BY e.{key}, e.{label} "
               f"HAVING COUNT(*) > {limit}")
        return self._ok(ctx.table_intent, sql,
                        f"Repeat {entity.name} (related count above "
                        f"{limit}).", 0.94)

    def _cx_having_threshold(self, ctx):
        q = ctx.q
        match = re.search(
            r"\b(more than|above|over|exceeding|greater than|at least) "
            r"([\d,]+(?:\.\d+)?)", q)
        if not match or any(w in q for w in ("bucket", "tier", "repeat",
                                             "monthly", "top ")):
            return None
        op = ">=" if match.group(1) == "at least" else ">"
        threshold = match.group(2).replace(",", "")
        # Dimension subject first: 'cities with revenue above X',
        # '<qualified dimension plural> with <measure> above X'.
        head = " ".join(q.strip().split()[:3])
        dim = None
        for width in (2, 1):
            dim = self._cx_dimension(
                ctx, " ".join(head.split()[:width]))
            if dim:
                break
        entity = self._cx_entity(ctx)
        subject_is_dim = dim is not None and (
            entity is None or dim[0] is entity
            or q.strip().startswith(
                (dim[1], _singular(dim[1]),
                 _singular(dim[0].name) + " ")))
        if subject_is_dim and not re.search(r"\bwho\b", q):
            return self._cx_having_dimension(ctx, dim, op, threshold)
        if entity is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        measure = self._cx_measure(
            ctx, entity, filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        targets = self._cx_related(ctx, entity, hits)
        if measure:
            targets = [measure[0]] + [t for t in targets
                                      if t is not measure[0]]
        if not targets:
            return None
        built = self._cx_tree(ctx, entity, targets)
        if built is None:
            return None
        from_sql, aliases = built
        agg = f"SUM({aliases[measure[0].name]}.{measure[1]})" \
            if measure else "COUNT(*)"
        key, label = self._cx_key(entity), entity.label_col()
        where = self._where(self._cx_hit_clauses(hits, aliases))
        sql = (f"SELECT e.{label}, {agg} AS total FROM {from_sql}{where} "
               f"GROUP BY e.{key}, e.{label} HAVING {agg} {op} "
               f"{threshold}")
        return self._ok(ctx.table_intent, sql,
                        f"HAVING on aggregated {entity.name} "
                        f"{measure[1] if measure else 'count'}.", 0.94)

    def _cx_having_dimension(self, ctx, dim, op, threshold):
        hits = self._cx_pick_hits(ctx, anchor=dim[0])
        measure = self._cx_measure(
            ctx, dim[0], filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        if measure is None:
            return None
        sql = self._cx_grouped_join(ctx, [dim], measure[0], measure, hits)
        if sql is None:
            return None
        # Rebuild with the measure alias the tree actually used.
        built = self._cx_tree(ctx, measure[0],
                              [dim[0]] + [h["table"] for h in hits])
        agg = f"SUM({built[1][measure[0].name]}.{measure[1]})"
        return self._ok(ctx.table_intent,
                        f"{sql} HAVING {agg} {op} {threshold}",
                        f"HAVING on {dim[1]} {measure[1]}.", 0.94)

    # ---- monthly windows / share -------------------------------------
    def _cx_monthly(self, ctx):
        q = ctx.q
        monthly = bool(re.search(
            r"\b(monthly|by month|month over month|month-over-month|"
            r"mom)\b", q))
        if monthly and re.search(r"\bdistinct\b", q):
            result = self._cx_distinct_by_period(ctx)
            if result:
                return result
        if monthly:
            result = self._cx_monthly_windows(ctx)
            if result:
                return result
        if re.search(r"\bshare\b", q) and " by " in q:
            return self._cx_share_by_dimension(ctx)
        return None

    def _cx_fact_table(self, ctx, anchor=None):
        """Measure+date table: mentioned first, else nearest to anchor,
        else the catalog's measure table with a date column."""
        candidates = [t for t in ctx.tables
                      if t.measure_col() and t.date_col()]
        if not candidates:
            candidates = [t for t in ctx.tables if t.date_col()]
        if not candidates:
            return None
        def score(table):
            dist = 99
            if anchor is not None:
                path = self._join_path(ctx.joins, anchor.name, table.name)
                dist = len(path) if path is not None else 99
            return (table not in ctx.mentioned, dist,
                    -len(self._cx_neighbors(ctx, table)))
        return min(candidates, key=score)

    def _cx_distinct_by_period(self, ctx):
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        fact = self._cx_fact_table(ctx, anchor=entity)
        if fact is None or fact is entity:
            return None
        path = self._join_path(ctx.joins, fact.name, entity.name)
        if not path:
            return None
        fk, date_col = path[0][1], fact.date_col()
        sql = (f"SELECT substr(CAST({date_col} AS TEXT),1,7) AS period, "
               f"COUNT(DISTINCT {fk}) AS {entity.name} FROM {fact.name} "
               f"GROUP BY period")
        return self._ok(ctx.intent, sql,
                        f"Distinct active {entity.name} per month.",
                        0.94)

    def _cx_monthly_windows(self, ctx):
        q = ctx.q
        fact = self._cx_fact_table(ctx)
        if fact is None:
            return None
        date_col = next((c for c in fact.columns if fact.is_date(c)
                         and c.replace("_", " ").split()[0] in q),
                        fact.date_col())
        wants_count = bool(re.search(r"\b(count|number of)\b", q)) \
            or (fact.name in q or _singular(fact.name) in q) \
            and not any(w in q for w in _REVENUE_WORDS)
        measure = fact.measure_col()
        agg = "COUNT(*) AS total" if wants_count or not measure \
            else f"SUM({measure}) AS total"
        base = (f"WITH m AS (SELECT substr(CAST({date_col} AS TEXT),1,7) "
                f"AS period, {agg} FROM {fact.name} GROUP BY period) ")
        if "growth" in q:
            sql = base + ("SELECT period, total, ROUND(100.0*(total-"
                          "LAG(total) OVER (ORDER BY period))/LAG(total) "
                          "OVER (ORDER BY period),2) AS growth_pct FROM m")
            note = "Month-over-month growth with LAG window."
        elif "share" in q:
            sql = base + ("SELECT period, total, ROUND(100.0*total/"
                          "SUM(total) OVER (),2) AS share_pct FROM m")
            note = "Monthly share of total."
        elif "running total" in q or "cumulative" in q:
            sql = base + ("SELECT period, total, SUM(total) OVER "
                          "(ORDER BY period) AS running_total FROM m")
            note = "Running total window over monthly totals."
        elif "moving average" in q:
            sql = base + ("SELECT period, total, AVG(total) OVER "
                          "(ORDER BY period ROWS BETWEEN 2 PRECEDING AND "
                          "CURRENT ROW) AS moving_average FROM m")
            note = "3-month moving average window."
        else:
            sql = base + "SELECT period, total FROM m ORDER BY period"
            note = f"Monthly totals from {fact.name}."
        return self._ok(ctx.intent, sql, note, 0.94)

    def _cx_share_by_dimension(self, ctx):
        match = re.search(r"\bby ((?:\w+ )?\w+)", ctx.q)
        found = self._cx_dimension_phrase(ctx, match.group(1)) \
            if match else None
        dim = (found[0], found[1]) if found else None
        if dim is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=dim[0])
        measure = self._cx_measure(
            ctx, dim[0], filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        base = measure[0] if measure else next(
            (t for t in ctx.mentioned if t.date_col()), dim[0])
        sql = self._cx_grouped_join(ctx, [dim], base, measure, hits)
        if sql is None:
            return None
        built = self._cx_tree(ctx, base,
                              [dim[0]] + [h["table"] for h in hits])
        if measure:
            agg = f"SUM({built[1][measure[0].name]}.{measure[1]})"
        else:
            agg = "COUNT(*)"
        sql = sql.replace(
            " FROM ", f", ROUND(100.0*{agg}/SUM({agg}) OVER (),2) "
            f"AS share_pct FROM ", 1)
        return self._ok(ctx.intent, sql,
                        f"Share percentage by {dim[1]}.", 0.94)

    # ---- top per group / rank ----------------------------------------
    def _cx_top_per_group(self, ctx):
        return self._cx_top_in_each(ctx) or self._cx_rank(ctx)

    def _cx_top_in_each(self, ctx):
        match = re.search(r"\btop (\w+) (?:in each|per|for each) (\w+)",
                          ctx.q)
        if not match:
            return None
        entity = next((t for t in ctx.tables
                       if match.group(1) in (t.name, _singular(t.name))),
                      None)
        dim = self._cx_dimension(ctx, match.group(2))
        if entity is None or dim is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        measure = self._cx_measure(
            ctx, entity, filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        if measure is None:
            return None
        built = self._cx_tree(
            ctx, entity, [measure[0], dim[0]]
            + [h["table"] for h in hits])
        if built is None:
            return None
        from_sql, aliases = built
        dim_expr = f"{aliases[dim[0].name]}.{dim[1]}"
        agg = f"SUM({aliases[measure[0].name]}.{measure[1]})"
        key, label = self._cx_key(entity), entity.label_col()
        where = self._where(self._cx_hit_clauses(hits, aliases))
        # Group first, rank over aliases second: a window over the
        # aggregate/grouping expression in the grouped SELECT is
        # rejected by MySQL/TiDB under ONLY_FULL_GROUP_BY.
        sql = (f"WITH grouped AS (SELECT {dim_expr} AS {dim[1]}, "
               f"e.{label} AS {label}, {agg} AS total FROM {from_sql}"
               f"{where} GROUP BY {dim_expr}, e.{key}, e.{label}), "
               f"x AS (SELECT {dim[1]}, {label}, total, ROW_NUMBER() "
               f"OVER (PARTITION BY {dim[1]} ORDER BY total DESC, "
               f"{label} ASC) AS rn FROM grouped) "
               f"SELECT {dim[1]}, {label}, total FROM x WHERE rn=1")
        return self._ok(ctx.table_intent, sql,
                        f"Top {_singular(entity.name)} per {dim[1]} via "
                        f"ROW_NUMBER partition.", 0.94)

    def _cx_rank(self, ctx):
        match = re.search(r"\btop (\d+)\b.*\brank\b", ctx.q)
        if not match:
            return None
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        measure = self._cx_measure(
            ctx, entity, filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        if measure is None:
            return None
        built = self._cx_tree(ctx, entity,
                              [measure[0]] + [h["table"] for h in hits])
        if built is None:
            return None
        from_sql, aliases = built
        agg = f"SUM({aliases[measure[0].name]}.{measure[1]})"
        key, label = self._cx_key(entity), entity.label_col()
        where = self._where(self._cx_hit_clauses(hits, aliases))
        sql = (f"WITH x AS (SELECT e.{label}, {agg} AS total FROM "
               f"{from_sql}{where} GROUP BY e.{key}, e.{label}) "
               f"SELECT {label}, total, RANK() OVER (ORDER BY total DESC) "
               f"AS rank FROM x ORDER BY total DESC "
               f"LIMIT {match.group(1)}")
        return self._ok(ctx.table_intent, sql,
                        f"{entity.name} ranking with RANK window.", 0.94)

    # ---- CASE buckets / tiers ----------------------------------------
    def _cx_buckets(self, ctx):
        q = ctx.q
        bounds = [int(x.replace(",", "")) for pair in
                  re.findall(r"under ([\d,]+)|above ([\d,]+)", q)
                  for x in pair if x]
        if len(bounds) < 2 or not re.search(r"\b(bucket|tier)s?\b", q):
            return None
        lo, hi = bounds[0], bounds[-1]
        case = (f"CASE WHEN {{expr}} < {lo} THEN 'under {lo}' "
                f"WHEN {{expr}} <= {hi} THEN '{lo} to {hi}' "
                f"ELSE 'above {hi}' END")
        entity = self._cx_entity(ctx)
        if "tier" in q and entity is not None:
            measure = self._cx_measure(ctx, entity, entity_anchor=True)
            if measure and measure[0] is not entity:
                path = self._join_path(ctx.joins, measure[0].name,
                                       entity.name)
                if path:
                    fk = path[0][1]
                    sql = (f"WITH x AS (SELECT {fk}, SUM({measure[1]}) "
                           f"AS total FROM {measure[0].name} "
                           f"GROUP BY {fk}) SELECT "
                           f"{case.format(expr='total')} AS tier, "
                           f"COUNT(*) AS count FROM x GROUP BY tier")
                    return self._ok(
                        ctx.intent, sql,
                        f"CASE {_singular(entity.name)} spending tiers "
                        f"over a CTE.", 0.94)
        fact = next((t for t in ctx.mentioned if t.measure_col()), None) \
            or self._cx_fact_table(ctx)
        if fact is None:
            return None
        explicit = self._cx_explicit_measure(ctx)
        col = explicit[1] if explicit and explicit[0] is fact \
            else fact.measure_col()
        if not col:
            return None
        sql = (f"SELECT {case.format(expr=col)} AS bucket, "
               f"COUNT(*) AS count FROM {fact.name} GROUP BY bucket")
        return self._ok(ctx.intent, sql,
                        f"CASE {fact.name} {col} buckets.", 0.94)

    # ---- cohort / above-average / rates ------------------------------
    def _cx_cohort_rates(self, ctx):
        return (self._cx_cohort_month(ctx)
                or self._cx_above_average(ctx)
                or self._cx_rate(ctx)
                or self._cx_cohort_filter(ctx))

    def _cx_cohort_month(self, ctx):
        """Entities by their own date-column month with joined revenue
        (entities by their joined/created month)."""
        match = re.search(r"\b(\w+) month\b", ctx.q)
        if not match:
            return None
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        date_col = next((c for c in entity.columns
                         if entity.is_date(c)
                         and c.split("_")[0] == match.group(1)), None)
        if date_col is None:
            return None
        measure = self._cx_measure(ctx, entity, entity_anchor=True)
        key = self._cx_key(entity)
        period = f"substr(CAST(e.{date_col} AS TEXT),1,7)"
        if measure:
            built = self._cx_tree(ctx, entity, [measure[0]], left=True)
            if built is None:
                return None
            from_sql, aliases = built
            total = f", SUM({aliases[measure[0].name]}.{measure[1]}) AS total"
        else:
            from_sql, total = f"{entity.name} e", ""
        sql = (f"SELECT {period} AS period, COUNT(DISTINCT e.{key}) AS "
               f"{entity.name}{total} FROM {from_sql} GROUP BY period")
        return self._ok(ctx.intent, sql,
                        f"{date_col} cohort with joined totals "
                        f"(LEFT JOIN).", 0.94)

    def _cx_above_average(self, ctx):
        q = ctx.q
        if not re.search(r"\b(above|over|higher than)\b.*\baverage\b", q):
            return None
        entity = self._cx_entity(ctx)
        if entity is None:
            return None
        dims = [(t, c) for _p, t, c in self._cx_dimensions_named(ctx)
                if t is entity and _col_kind(t, c) == "dimension"]
        explicit = self._cx_explicit_measure(ctx)
        # Correlated vs same-dimension average (priced above the
        # average price in their dimension group).
        if dims and explicit and explicit[0] is entity:
            dim_col = dims[0][1]
            sql = (f"SELECT COUNT(*) AS total FROM {entity.name} e WHERE "
                   f"e.{explicit[1]} > (SELECT AVG({explicit[1]}) FROM "
                   f"{entity.name} x WHERE x.{dim_col} = e.{dim_col})")
            return self._ok(ctx.intent, sql,
                            f"Correlated subquery vs {dim_col} average.",
                            0.94)
        # Per-entity aggregate above its average (spending).
        if any(w in q for w in ("spending", "spent", "revenue", "sales")) \
                and not (explicit and explicit[0] is entity):
            measure = self._cx_measure(ctx, entity, entity_anchor=True)
            if measure and measure[0] is not entity:
                path = self._join_path(ctx.joins, measure[0].name,
                                       entity.name)
                if path:
                    fk = path[0][1]
                    sql = (f"WITH x AS (SELECT {fk}, SUM({measure[1]}) "
                           f"AS total FROM {measure[0].name} "
                           f"GROUP BY {fk}) SELECT COUNT(*) AS total "
                           f"FROM x WHERE total > "
                           f"(SELECT AVG(total) FROM x)")
                    return self._ok(
                        ctx.intent, sql,
                        f"Above-average {_singular(entity.name)} totals "
                        f"via CTE + subquery.", 0.94)
        # Row-level measure above its average (fact rows above the
        # average order amount).
        table = explicit[0] if explicit else entity
        col = explicit[1] if explicit else table.measure_col()
        if not col:
            return None
        sql = (f"SELECT COUNT(*) AS total FROM {table.name} WHERE {col} "
               f"> (SELECT AVG({col}) FROM {table.name})")
        return self._ok(ctx.intent, sql,
                        f"{table.name} above average {col} via scalar "
                        f"subquery.", 0.94)

    def _cx_rate(self, ctx):
        """Value share/rate: conditional aggregation over the table
        carrying the named value, optionally grouped by a dimension."""
        q = ctx.q
        if not re.search(r"\b(rate|percentage|percent|share)\b", q):
            return None
        entity = self._cx_entity(ctx)
        hits = self._cx_pick_hits(ctx, anchor=entity)
        if not hits:
            return None
        hit = hits[0]
        base = hit["table"]
        word = re.search(r"\b(\w+) rate\b", q)
        alias = (f"{word.group(1)}_pct" if word else
                 re.sub(r"[^a-z0-9]+", "_",
                        str(hit["value"]).lower()) + "_pct")
        cond = (f"{hit['col']} = '{self._cx_escape(hit['value'])}'")
        dim_match = re.search(r"\bby ((?:\w+ )?\w+)", q)
        found = self._cx_dimension_phrase(ctx, dim_match.group(1)) \
            if dim_match else None
        dim = (found[0], found[1]) if found else None
        if dim is not None:
            built = self._cx_tree(ctx, base, [dim[0]])
            if built is None:
                return None
            from_sql, aliases = built
            dim_expr = f"{aliases[dim[0].name]}.{dim[1]}"
            cond = f"e.{cond}"
            sql = (f"SELECT {dim_expr} AS {dim[1]}, ROUND(100.0*SUM(CASE "
                   f"WHEN {cond} THEN 1 ELSE 0 END)/COUNT(*),2) AS "
                   f"{alias} FROM {from_sql} GROUP BY {dim_expr}")
            return self._ok(ctx.intent, sql,
                            f"{hit['value']} rate by {dim[1]}.", 0.94)
        measure = base.measure_col()
        if not measure:
            return None
        sql = (f"SELECT ROUND(100.0*SUM(CASE WHEN {cond} THEN {measure} "
               f"ELSE 0 END)/SUM({measure}),2) AS {alias} FROM {base.name}")
        return self._ok(ctx.intent, sql,
                        f"Conditional aggregation for {hit['value']} "
                        f"share of {measure}.", 0.94)

    def _cx_cohort_filter(self, ctx):
        """Grouped measure for entities from a stated year with a
        related-table value filter (signed up in 2025, ordered via
        a named channel, revenue by dimension)."""
        q = ctx.q
        year = re.search(r"\b(20\d{2})\b", q)
        dim_match = re.search(r"\bby ((?:\w+ )?\w+)", q)
        if not year or not dim_match:
            return None
        found = self._cx_dimension_phrase(ctx, dim_match.group(1))
        dim = (found[0], found[1]) if found else None
        entity = dim[0] if dim else None
        if dim is None or entity.date_col() is None:
            return None
        date_col = entity.date_col()
        stem = date_col.split("_")[0]
        if not any(tok.startswith(stem[:4]) or stem.startswith(tok[:4])
                   for tok in re.findall(r"[a-z]+", q) if len(tok) >= 4):
            return None
        hits = self._cx_pick_hits(ctx, anchor=entity)
        measure = self._cx_measure(
            ctx, entity, filter_tables=[h["table"] for h in hits],
            entity_anchor=True)
        if measure is None:
            return None
        sql = self._cx_grouped_join(ctx, [dim], measure[0], measure, hits)
        if sql is None:
            return None
        built = self._cx_tree(ctx, measure[0],
                              [dim[0]] + [h["table"] for h in hits])
        year_clause = (f"substr(CAST({built[1][entity.name]}.{date_col} "
                       f"AS TEXT),1,4) = '{year.group(1)}'")
        sql = (sql.replace(" GROUP BY ",
                           f"{' AND ' if ' WHERE ' in sql else ' WHERE '}"
                           f"{year_clause} GROUP BY ", 1))
        return self._ok(ctx.intent, sql,
                        f"Cohort year + value filtered join by "
                        f"{dim[1]}.", 0.94)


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
        wants_count = "most purchases" in q or any(
            phrase in q for table in tables if table is not entity
            for form in (table.name, _singular(table.name))
            for phrase in (f"most {form}", f"number of {form}",
                           f"{form} count"))
        by_entity = re.search(r"\bby (\w+)\s*$", q.strip())
        if by_entity and "most" in q:
            # 'most <related> by <entity>': rank entities by related
            # row count, not the related table by its measure.
            named = next((t for t in tables if by_entity.group(1) in
                          (t.name, _singular(t.name))), None)
            if named is not None and named is not entity:
                entity, wants_count = named, True
        if entity.measure_col() and not wants_count and not any(
                w in q for w in _REVENUE_WORDS + ("spending", "sales")):
            label = entity.label_col()
            sql = (f"SELECT {label}, {entity.measure_col()} FROM {entity.name} "
                   f"ORDER BY {entity.measure_col()} DESC LIMIT {limit}")
            return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                            sql, f"Top {limit} {entity.name} by "
                            f"{entity.measure_col()}.", confidence=0.9)
        # Join entity -> measure table when they differ (top entity by spend).
        measure_table = self._measure_table(q, tables)
        if measure_table is None or measure_table.name == entity.name:
            # Top entity with no measure word: rank by joined spend.
            candidates = [t for t in tables if t.name != entity.name
                          and t.measure_col()
                          and self._join_path(joins, entity.name, t.name)]
            candidates.sort(key=lambda t: (
                len(self._join_path(joins, entity.name, t.name)),
                t.date_col() is None))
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
                alias = "count" if wants_count else "total"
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
        by = re.search(r"\b(?:by|per|for each)\s+"
                       r"([a-z_]+(?:\s+[a-z_]+)?)", q)
        temporal = any(w in q for w in ("by month", "monthly", "over time",
                                        "trend", "by year", "by day",
                                        "signup year", "by signup"))
        dim_phrase = by.group(1).strip() if by else None
        if dim_phrase:
            words = [w for w in dim_phrase.split()
                     if w not in ("in", "of", "for", "chart", "graph", "please")]
            dim_phrase = " ".join(words) or None
        if not dim_phrase:
            top_dim = re.search(
                r"\b(?:top\s+\d+|which)\s+([a-z]+(?:\s+[a-z]+)?)"
                r"(?:\s+(?:has|have|by|with)\b|$)", q)
            if top_dim:
                dim_phrase = top_dim.group(1).strip()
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
            phrase = " ".join(words)
            scored = []
            for table in ordered:
                for col in table.columns:
                    if not _is_dimension(table, col):
                        continue
                    full = " ".join(_col_parts(col))
                    if col in table.pk and phrase != full:
                        # Row-identity column named by its row noun
                        # ("by trips" -> trip_id) counts rows; it is
                        # never a grouping dimension beside a real
                        # one.  Explicit "by trip id" still groups.
                        continue
                    base = " ".join(_col_base(table, col))
                    score = 0
                    if phrase in (full, base):
                        score = 100 + len(phrase)
                    elif words[-1] in _col_base(table, col):
                        score = 60
                    elif _singular(words[-1]) in _col_parts(col):
                        score = 40
                    if score and table is mentioned:
                        score += 5
                    if score:
                        scored.append((score, table, col))
            if scored:
                scored.sort(key=lambda item: -item[0])
                dim_table, dim_col = scored[0][1], scored[0][2]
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
            # fact rows grouped by entity id -> show the entity label via join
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
            " LIMIT 5" if re.search(r"\b(most|highest|largest|biggest)\b", q) else ""
        sql = (f"SELECT {dim_expr} AS {dim_label}, {agg} AS {alias} FROM {from_sql}"
               f"{self._where(clauses)} GROUP BY {dim_expr} ORDER BY {order}{limit}")
        _explicit = next((t for t in ("pie", "bar", "line")
                          if re.search(rf"\b{t}\b", q)), "")
        _chart_type = "line" if temporal else (_explicit or "bar")
        chart = ChartSpec(_chart_type, dim_label, alias,
                          f"{alias} by {dim_label}") \
            if intent is Intent.CHART and self._chart_sane(
                _chart_type, dim_label, alias) else None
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
        if any(w in q for w in ("how many", "number of")) \
                and not wants_revenue and not wants_avg \
                and self._explicit_measure(q, tables) is None:
            return None  # "how many <entity> total" is a count
        explicit = self._explicit_measure(q, tables)
        if explicit is not None:
            table, col = explicit
        elif wants_total and not wants_revenue and not any(
                w in q for w in ("amount", "price", "value")):
            table = self._mentioned(q, tables)  # "total <table>" = count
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
        expr = f"COALESCE({func}({col}), 0)" if func == "SUM" \
            else f"{func}({col})"
        sql = f"SELECT {expr} AS {alias} FROM {table.name}{self._where(clauses)}"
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
