"""Layer 1+7: query planner/decomposition + conversation follow-up resolution."""
import re

COMPLEX = re.compile(
    r"\b(compare|versus|vs\.?|growth|trend|month over month|year over year|"
    r"top \d+ .* (and|with)|average .* per|ratio|percentage|share of|"
    r"who .* most|repeat|retention|churn)\b", re.I)
FOLLOWUP = re.compile(
    r"^\s*(only|just|now|and|also|same|filter|break ?down|split|group|"
    r"compare|what about|how about)\b", re.I)


def plan_question(question: str, tables, metrics=None) -> dict:
    """Decompose into steps the generator must follow (CTE-shaped plan)."""
    steps = ["1. Identify the measure and filters from the question and glossary."]
    q = question.lower()
    names = [t.name for t in tables]
    if len(names) > 1:
        steps.append(f"2. Join only needed tables ({', '.join(names)}) via catalog join keys; "
                     "aggregate before joining to avoid fan-out.")
    if re.search(r"\bby \w+", q):
        steps.append("3. GROUP BY the requested dimension; ORDER BY the measure DESC.")
    if COMPLEX.search(question):
        steps.append("4. Complex question: build a CTE per sub-question "
                     "(base aggregation, comparison/previous period, ratio), "
                     "then compose the final SELECT from the CTEs.")
    if metrics:
        steps.append("5. Reuse semantic metric expressions exactly: "
                     + ", ".join(m["name"] for m in metrics) + ".")
    steps.append("Return one read-only SELECT/WITH in the structured JSON.")
    return {"complex": bool(COMPLEX.search(question)), "steps": steps,
            "tables": names}


def plan_prompt(plan: dict) -> str:
    return "PLAN:\n" + "\n".join(plan["steps"])


def resolve_followup(question: str, history: list[dict]) -> tuple[str, bool]:
    """Rewrite a follow-up against the previous turn; returns (question, is_followup)."""
    if not history or not FOLLOWUP.search(question):
        return question, False
    prev = history[0]  # most recent first
    prev_q = prev.get("question", "")
    if not prev_q:
        return question, False
    cleaned = re.sub(r"^\s*(now|and|also)\s+", "", question, flags=re.I)
    switch = re.match(r"(?:what about|how about|by|split by|group by)\s+"
                      r"(.+?)\??$", cleaned, flags=re.I)
    if switch:
        # dimension switch: keep prior constraints, new dimension last
        return f"{prev_q} by {switch.group(1)}", True
    return f"{prev_q} — follow-up: {cleaned}", True
