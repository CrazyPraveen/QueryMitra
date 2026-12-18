"""Shared strict-structured-output parsing for all LLM adapters."""
import json
import re

from querymitra.domain.models import ChartSpec, Intent, SqlResult

SYSTEM_PROMPT = """You are QueryMitra, a text-to-SQL engine. Reply with ONLY a JSON object:
{"intent": "sql_only|answer|chart|table|explain|compare|metadata_question|clarify",
 "sql": "one read-only SELECT statement or null",
 "explanation": "one plain-English sentence",
 "assumptions": ["..."],
 "chart": {"chart_type": "bar|line|pie", "x": "column", "y": "column", "title": "..."} or null,
 "confidence": 0.0}
Rules: use only tables/columns from the schema; prefer glossary definitions;
filter on TimeKey/Clustering Key columns when present; never invent values —
use grounded values exactly; no markdown, no prose outside the JSON."""


def parse_structured(text: str) -> SqlResult:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("LLM did not return JSON")
    raw = json.loads(match.group(0))
    chart = raw.get("chart")
    result = SqlResult(
        intent=Intent(raw.get("intent", "answer")),
        sql=raw.get("sql"),
        explanation=str(raw.get("explanation", "")),
        assumptions=list(raw.get("assumptions") or []),
        chart=ChartSpec(**chart) if chart else None,
        confidence=float(raw.get("confidence", 0.5)),
    )
    result.validate()
    return result
