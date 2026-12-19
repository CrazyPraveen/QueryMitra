"""Strict domain models. Every LLM response must validate against these."""
from dataclasses import dataclass, field
from enum import Enum


class Intent(str, Enum):
    SQL_ONLY = "sql_only"
    ANSWER = "answer"
    CHART = "chart"
    TABLE = "table"
    EXPLAIN = "explain"
    COMPARE = "compare"
    METADATA = "metadata_question"
    CLARIFY = "clarify"
    FORECAST = "forecast"
    ANOMALY = "anomaly"
    REPORT = "report"
    TROUBLESHOOT = "troubleshoot"
    DATA_QUALITY = "data_quality"
    FOLLOWUP = "followup"
    CORRECTION = "correction"


@dataclass(frozen=True)
class ChartSpec:
    chart_type: str            # bar | line | pie | scatter | area
    x: str
    y: str
    title: str = ""


@dataclass(frozen=True)
class SqlResult:
    """The one structured shape the LLM is allowed to return."""
    intent: Intent
    sql: str | None
    explanation: str
    assumptions: list[str] = field(default_factory=list)
    chart: ChartSpec | None = None
    confidence: float = 0.0
    understanding: dict = field(default_factory=dict)

    def validate(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.intent in (Intent.SQL_ONLY, Intent.ANSWER, Intent.CHART,
                           Intent.TABLE, Intent.COMPARE) and not self.sql:
            raise ValueError(f"intent {self.intent.value} requires sql")
        if self.sql:
            head = self.sql.strip().lstrip("(").split(None, 1)[0].upper()
            if head not in ("SELECT", "WITH"):
                raise ValueError("only read-only SELECT/WITH queries are allowed")
        if self.intent is Intent.CHART and self.chart is None:
            raise ValueError("chart intent requires a chart spec")
