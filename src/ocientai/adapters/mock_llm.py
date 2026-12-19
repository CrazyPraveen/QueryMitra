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

from ocientai.domain.models import ChartSpec, Intent, SqlResult

# Words that signal a measure rather than a dimension/entity.
_REVENUE_WORDS = ("revenue", "sales", "income", "earnings", "spending", "spent")
_MEASURE_HINTS = ("amount", "price", "revenue", "total", "value", "cost")
_DIM_HINTS = ("city", "channel", "status", "category", "segment", "device",
              "type", "state", "country", "region", "name")
_DATE_HINTS = ("_ts", "_date", "date", "time", "_at")


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


class _Table:
    def __init__(self, name: str, cols_text: str):
        self.name = name
        self.columns: list[str] = []
        self.values: dict[str, list[str]] = {}
        for chunk in cols_text.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            col = chunk.split()[0]
            self.columns.append(col)
            match = re.search(r"values=([^\s]+)", chunk)
            if match:
                self.values[col] = match.group(1).split("|")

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
        question = user_prompt.rsplit("QUESTION:", 1)[-1].strip()
        q = " " + question.lower().strip(" ?.!,") + " "
        tables = [_Table(name, cols) for name, cols in
                  re.findall(r"TABLE (\w+) \(([^)]*)\)", user_prompt)]
        if not tables:
            return self._clarify("No schema available — run metadata first.")
        joins = re.findall(r"JOIN (\w+)\.(\w+) = (\w+)\.(\w+)", user_prompt)
        grounded = [(t, c, v) for t, c, v in re.findall(
            r"(\w+)\.(\w+) = '([^']+)'", user_prompt.split("QUESTION:")[0])]

        intent = Intent.ANSWER
        if re.search(r"\b(sql|query) (for|to)\b|give me (the )?sql|write (a )?query", q):
            intent = Intent.SQL_ONLY
        elif any(w in q for w in ("chart", "graph", "plot", "trend", "visual")):
            intent = Intent.CHART
        elif any(w in q for w in ("list", "show", "top ")):
            intent = Intent.TABLE

        result = (self._compare(q, tables, intent)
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
        for table in tables:
            if f" {table.name} " in q or f" {_singular(table.name)} " in q \
                    or f" {_singular(table.name)}s " in q:
                return table
        return None

    @staticmethod
    def _filters(q: str, tables: list[_Table],
                 grounded: list[tuple[str, str, str]],
                 alias: dict[str, str] | None = None) -> list[str]:
        """WHERE clauses from grounded values, known distinct values, years."""
        alias = alias or {}
        clauses: list[str] = []
        seen: set[tuple[str, str]] = set()
        candidates = list(grounded)
        for table in tables:
            for col, values in table.values.items():
                for value in values:
                    if value and f" {value.lower()} " in q:
                        candidates.append((table.name, col, value))
        for table_name, col, value in candidates:
            if (table_name, col) in seen or value.lower() not in q \
                    or re.fullmatch(r"[\d.]+", value or ""):
                continue
            seen.add((table_name, col))
            prefix = alias.get(table_name, table_name)
            clauses.append(f"{prefix}.{col} = '{value.replace(chr(39), chr(39) * 2)}'")
        year = re.search(r"\b(20\d{2})\b", q)
        if year:
            for table in tables:
                date_col = table.date_col()
                if date_col:
                    prefix = alias.get(table.name, table.name)
                    clauses.append(
                        f"substr(CAST({prefix}.{date_col} AS TEXT), 1, 4) = '{year.group(1)}'")
                    break
        return clauses

    @staticmethod
    def _where(clauses: list[str]) -> str:
        return (" WHERE " + " AND ".join(clauses)) if clauses else ""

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

    # ---------------------------------------------------------- top N
    def _top_n(self, q, tables, joins, intent):
        match = re.search(r"\btop\s+(\d+)\b|\bhighest\b|\bbest\b|\bmost\b", q)
        if not match or not any(w in q for w in ("top", "highest", "best", "most")):
            return None
        limit = int(match.group(1)) if match.group(1) else 5
        entity = self._mentioned(q, tables)
        if entity is None:
            return None
        wants_count = any(w in q for w in ("most orders", "number of orders",
                                           "order count", "most purchases"))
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
        measure = entity.measure_col()
        if measure and not wants_count:
            label = entity.label_col()
            sql = (f"SELECT {label}, {measure} FROM {entity.name} "
                   f"ORDER BY {measure} DESC LIMIT {limit}")
            return self._ok(Intent.TABLE if intent is Intent.ANSWER else intent,
                            sql, f"Top {limit} {entity.name} by {measure}.",
                            confidence=0.9)
        return None

    # ---------------------------------------------------------- grouped
    def _grouped(self, q, tables, joins, grounded, intent):
        by = re.search(r"\bby\s+(\w+)", q)
        temporal = any(w in q for w in ("by month", "monthly", "over time",
                                        "trend", "by year", "by day"))
        dim_word = by.group(1) if by else None
        if not dim_word and not temporal:
            return None
        # Dimension may live on another table than the measure (revenue by city).
        dim_table = dim_col = None
        if dim_word and dim_word not in ("month", "year", "day", "date"):
            for table in tables:
                for col in table.columns:
                    if dim_word in col or _singular(dim_word) in col:
                        dim_table, dim_col = table, col
                        break
                if dim_table:
                    break
            if dim_table is None:
                return None
        wants_revenue = any(w in q for w in _REVENUE_WORDS + ("total", "amount"))
        measure_table = self._measure_table(q, tables) if wants_revenue else \
            (self._mentioned(q, tables) or dim_table)
        if measure_table is None:
            return None
        if temporal:
            date_col = measure_table.date_col()
            if not date_col:
                return None
            width = 4 if "year" in q else 10 if "day" in q else 7
            dim_expr = f"substr(CAST({date_col} AS TEXT), 1, {width})"
            dim_label = "period"
            dim_table = measure_table
        else:
            dim_expr = f"d.{dim_col}" if dim_table.name != measure_table.name else dim_col
            dim_label = dim_col
        agg_col = measure_table.measure_col() if wants_revenue else None
        joined = dim_table.name != measure_table.name
        agg = f"SUM({'m.' if joined else ''}{agg_col})" if agg_col else "COUNT(*)"
        alias = "total" if agg_col else "count"
        built = self._from_with_path(measure_table, dim_table, joins)
        if built is None:
            return None
        from_sql = built[0]
        clauses = self._filters(q, tables, grounded,
                                {measure_table.name: "m" if joined else measure_table.name,
                                 dim_table.name: "d" if joined else measure_table.name})
        order = dim_label if temporal else alias + " DESC"
        sql = (f"SELECT {dim_expr} AS {dim_label}, {agg} AS {alias} FROM {from_sql}"
               f"{self._where(clauses)} GROUP BY {dim_expr} ORDER BY {order}")
        chart = ChartSpec("line" if temporal else "bar", dim_label, alias,
                          f"{alias} by {dim_label}") \
            if intent is Intent.CHART else None
        return self._ok(intent, sql,
                        f"{'Revenue' if agg_col else 'Count'} by {dim_label} "
                        f"from {measure_table.name}.", confidence=0.92, chart=chart)

    # ---------------------------------------------------------- aggregate
    def _aggregate(self, q, tables, grounded, intent):
        wants_revenue = any(w in q for w in _REVENUE_WORDS)
        wants_avg = any(w in q for w in ("average", "avg", "mean"))
        wants_total = wants_revenue or "total" in q
        if not (wants_total or wants_avg) or " by " in q or " top " in q:
            return None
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
        if not any(w in q for w in ("how many", "count", "number of", "total number")):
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
