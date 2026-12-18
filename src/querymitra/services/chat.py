"""Chat engine: intent router -> retrieval -> generation -> guardrails -> execution."""
import re
import time
from dataclasses import asdict

from querymitra.adapters.llm_common import SYSTEM_PROMPT
from querymitra.config import AppConfig
from querymitra.domain.models import Intent
from querymitra.services import guardrails, retrieval

INTENT_PATTERNS = [
    (Intent.SQL_ONLY, re.compile(r"\b(sql|query) (for|to)\b|give me (the )?sql|write (a )?query", re.I)),
    (Intent.CHART, re.compile(r"\b(chart|graph|plot|trend|visualise|visualize)\b", re.I)),
    (Intent.EXPLAIN, re.compile(r"\b(explain|what does|meaning of)\b", re.I)),
    (Intent.METADATA, re.compile(r"\b(what tables|which columns|schema|describe)\b", re.I)),
    (Intent.COMPARE, re.compile(r"\b(compare|vs\.?|versus|difference between)\b", re.I)),
    (Intent.TABLE, re.compile(r"\b(list|show|top \d+)\b", re.I)),
]


def route_intent(question: str) -> Intent:
    for intent, pattern in INTENT_PATTERNS:
        if pattern.search(question):
            return intent
    return Intent.ANSWER


class ChatEngine:
    def __init__(self, adapter, store, llm, config: AppConfig, embedder=None):
        self.adapter, self.store, self.llm, self.config = adapter, store, llm, config
        self.embedder = embedder

    def ask(self, question: str) -> dict:
        started = time.time()
        catalog = self.store.load_catalog()
        if catalog is None:
            return {"intent": "clarify", "answer": "No database catalog yet — run Run All first.",
                    "sql": None, "rows": [], "columns": [], "chart": None}
        glossary = self.store.load_glossary()
        intent = route_intent(question)
        if intent is Intent.METADATA:
            answer = "Tables: " + ", ".join(
                f"{t.name} ({len(t.columns)} columns)" for t in catalog.tables)
            return self._finish(question, intent, None, answer, [], [], None, [], started)
        tables = retrieval.link_schema(question, catalog, glossary, self.config.top_k_tables,
                                       embedder=self.embedder)
        grounded = retrieval.ground_values(question, tables)
        examples = retrieval.retrieve_examples(question, self.store.examples(),
                                               self.config.top_k_examples,
                                               embedder=self.embedder)
        prompt = self._prompt(question, intent, tables, catalog, glossary, grounded,
                              examples, getattr(self.adapter, 'dialect', 'ansi'))
        result, error = None, None
        for _attempt in range(self.config.self_correction_retries + 1):
            try:
                result = self.llm.generate_sql(SYSTEM_PROMPT, prompt)
                if result.sql:
                    result = self._with_sql(result, guardrails.validate_sql(result.sql))
                break
            except Exception as exc:  # self-correction: feed the error back
                error = str(exc)
                prompt += f"\nPREVIOUS ATTEMPT FAILED: {error}\nReturn corrected JSON only."
                result = None
        if result is None:
            return self._finish(question, Intent.CLARIFY, None,
                                f"I could not generate a valid query ({error}). "
                                "Try rephrasing or naming the table.", [], [], None, [], started)
        if intent is not Intent.ANSWER:
            result = self._with_intent(result, intent)
        warnings = guardrails.ocient_warnings(result.sql or "", catalog)
        columns, rows = [], []
        if result.sql and result.intent is not Intent.SQL_ONLY:
            sql = guardrails.apply_limit(result.sql, self.config.row_limit,
                                        getattr(self.adapter, 'dialect', 'ansi'))
            try:
                columns, rows = self.adapter.execute_readonly(
                    sql, self.config.row_limit, self.config.query_timeout_seconds)
            except Exception as exc:  # one execution-feedback correction round
                corrected = self.llm.generate_sql(
                    SYSTEM_PROMPT, prompt + f"\nEXECUTION ERROR: {exc}\nReturn corrected JSON only.")
                sql = guardrails.apply_limit(guardrails.validate_sql(corrected.sql),
                                             self.config.row_limit,
                                             getattr(self.adapter, 'dialect', 'ansi'))
                columns, rows = self.adapter.execute_readonly(
                    sql, self.config.row_limit, self.config.query_timeout_seconds)
                result = corrected
        answer = self._answer(result, columns, rows)
        chart = asdict(result.chart) if result.chart else self._auto_chart(result, columns, rows)
        if chart and chart.get("chart_type") == "bar" and columns and any(
                w in columns[0].lower() for w in ("date", "ts", "time", "month", "day", "year")):
            chart["chart_type"] = "line"
        return self._finish(question, result.intent, result.sql, answer, columns,
                            [list(r) for r in rows], chart, warnings, started,
                            explanation=result.explanation, confidence=result.confidence,
                            assumptions=result.assumptions)

    # --- helpers ---
    @staticmethod
    def _prompt(question, intent, tables, catalog, glossary, grounded, examples,
                dialect: str = 'ansi') -> str:
        parts = [f"INTENT: {intent.value}", f"DIALECT: {dialect}",
                 "SCHEMA:\n" + retrieval.schema_prompt(tables, catalog, glossary)]
        if grounded:
            parts.append("GROUNDED VALUES: " + "; ".join(
                f"{g['table']}.{g['column']} = '{g['value']}'" for g in grounded))
        for example in examples:
            parts.append(f"EXAMPLE Q: {example['question']}\nEXAMPLE SQL: {example['sql']}")
        parts.append(f"QUESTION: {question}")
        return "\n\n".join(parts)

    @staticmethod
    def _with_sql(result, sql):
        from dataclasses import replace
        return replace(result, sql=sql)

    @staticmethod
    def _with_intent(result, intent):
        from dataclasses import replace
        chart = result.chart
        if intent is Intent.CHART and chart is None:
            from querymitra.domain.models import ChartSpec
            chart = ChartSpec("bar", "", "", "")
        return replace(result, intent=intent, chart=chart)

    @staticmethod
    def _answer(result, columns, rows) -> str:
        if result.intent is Intent.SQL_ONLY:
            return result.explanation or "Here is the SQL."
        if not rows:
            return "No matching rows found."
        if len(rows) == 1 and len(columns) == 1:
            return f"{columns[0].replace('_', ' ')}: {rows[0][0]}"
        top = rows[0]
        return (f"{len(rows)} row(s). Top result: "
                + ", ".join(f"{c}={v}" for c, v in zip(columns, top)) + ".")

    @staticmethod
    def _auto_chart(result, columns, rows):
        if result.intent in (Intent.CHART, Intent.COMPARE) and len(columns) >= 2 and rows:
            temporal = any(w in columns[0].lower()
                           for w in ("date", "ts", "time", "month", "day", "year"))
            return {"chart_type": "line" if temporal else "bar",
                    "x": columns[0], "y": columns[1], "title": result.explanation}
        return None

    def _finish(self, question, intent, sql, answer, columns, rows, chart, warnings,
                started, **extra) -> dict:
        self.store.add_history(question, intent.value, sql, answer)
        return {"intent": intent.value, "sql": sql, "answer": answer, "columns": columns,
                "rows": rows, "chart": chart, "warnings": warnings,
                "latency_ms": round((time.time() - started) * 1000), **extra}
