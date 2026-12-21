"""Shared strict-structured-output parsing for all LLM adapters."""
import json
import re

from ocientai.domain.models import ChartSpec, Intent, SqlResult

def system_prompt(tenant_id: str = "") -> str:
    """LLM system prompt from config/prompts.toml (hot-reloaded,
    per-tenant override config/tenants/<tenant>.prompts.toml)."""
    from ocientai.services.rules_config import load_rules
    prompt = load_rules("prompts", tenant_id).get("llm", {}) \
        .get("system_prompt", "")
    return prompt or "You are OcientAI, a text-to-SQL engine. " \
                     "Reply with ONLY a JSON object."


def prompt_examples(question: str, tenant_id: str = "",
                    top_k: int = 3) -> list:
    """Retrieve top-k from the 500+ prompt example bank by token
    overlap. The bank is never injected wholesale into a prompt."""
    from ocientai.services.rules_config import load_rules
    examples = load_rules("prompts", tenant_id).get("examples", []) or []
    words = set(question.lower().split())
    scored = sorted(
        examples,
        key=lambda e: -len(words & set(str(e.get("question", ""))
                                       .lower().split())))
    return [e for e in scored[:top_k]
            if words & set(str(e.get("question", "")).lower().split())]


SYSTEM_PROMPT = system_prompt()


def parse_structured(text: str) -> SqlResult:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("LLM did not return JSON")
    raw = json.loads(match.group(0))
    chart = raw.get("chart")
    _intent = str(raw.get("intent", "answer"))
    if not raw.get("sql") and _intent in ("answer", "table", "compare", "explain", "metadata", "metadata_question"):
        _intent = "metadata_question" if _intent.startswith("metadata") else "explain"
    result = SqlResult(
        intent=Intent(_intent),
        sql=raw.get("sql"),
        explanation=str(raw.get("explanation", "")),
        assumptions=list(raw.get("assumptions") or []),
        chart=ChartSpec(**chart) if chart else None,
        confidence=float(raw.get("confidence", 0.5)),
        understanding=raw.get("understanding") or {},
    )
    result.validate()
    return result
