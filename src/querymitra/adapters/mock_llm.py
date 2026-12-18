"""Deterministic mock LLM: heuristic SQL from the schema prompt.

Lets the whole pipeline (and the demo/evals) run with no model/GPU.
Real deployments select ollama/openai_compatible in config instead.
"""
import re

from querymitra.domain.models import ChartSpec, Intent, SqlResult


class MockLlmProvider:
    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        question = user_prompt.rsplit("QUESTION:", 1)[-1].strip().lower()
        tables = re.findall(r"TABLE (\w+) \(([^)]*)\)", user_prompt)
        if not tables:
            result = SqlResult(Intent.CLARIFY, None,
                               "No schema available — run metadata first.", confidence=0.3)
            result.validate()
            return result
        # pick the table whose name (or singular) appears in the question
        chosen = next(((name, cols) for name, cols in tables
                       if name.rstrip("s") in question or name in question), tables[0])
        name, cols_text = chosen
        columns = [c.strip().split()[0] for c in cols_text.split(";") if c.strip()]
        intent = Intent.SQL_ONLY if "sql" in question else Intent.ANSWER
        if any(w in question for w in ("chart", "trend", "graph", "plot")):
            intent = Intent.CHART
        by = re.search(r"\bby (\w+)", question)
        group_col = next((c for c in columns if by and by.group(1) in c), None)
        amount_col = next((c for c in columns if any(w in c for w in ("amount", "price", "revenue"))), None)
        if group_col and amount_col and any(w in question for w in ("revenue", "total", "sales", "amount")):
            sql = (f"SELECT {group_col}, SUM({amount_col}) AS total FROM {name} "
                   f"GROUP BY {group_col} ORDER BY total DESC")
            chart = ChartSpec("bar", group_col, "total", f"Total by {group_col}") \
                if intent is Intent.CHART else None
        elif group_col:
            sql = f"SELECT {group_col}, COUNT(*) AS total FROM {name} GROUP BY {group_col} ORDER BY total DESC"
            chart = ChartSpec("bar", group_col, "total", f"Count by {group_col}") \
                if intent is Intent.CHART else None
        elif any(w in question for w in ("how many", "count", "number of")):
            sql = f"SELECT COUNT(*) AS total FROM {name}"
            chart = None
        else:
            sql = f"SELECT {', '.join(columns[:6])} FROM {name}"
            chart = None
            if intent is Intent.CHART:
                intent = Intent.TABLE
        result = SqlResult(intent, sql, f"Mock-generated query over {name}.",
                           assumptions=["mock provider"], chart=chart, confidence=0.6)
        result.validate()
        return result
