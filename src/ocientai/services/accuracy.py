"""Per-tenant accuracy measurement against golden questions.

Accuracy definition (rollout gate): a golden case passes when the
answer's rows match the gold SQL's rows (order-insensitive), OR when
the expected behaviour is clarify/no-sql and the system correctly
clarifies/redirects without running a query. Correct clarifications
count as correct; confident-but-wrong answers are tracked separately
(the metric that must stay near zero for trust).
"""
from __future__ import annotations

from ocientai.core.logging_setup import get_logger

log = get_logger("accuracy")

CONFIDENT = 0.8


def _norm_rows(rows) -> list[tuple]:
    out = []
    for row in rows or []:
        out.append(tuple(round(v, 4) if isinstance(v, float) else v
                         for v in row))
    return sorted(out, key=repr)


def run_golden(engine, store, adapter, config=None,
               gate: float = 0.98) -> dict:
    """Run this tenant's golden questions through its own engine."""
    cases = store.golden_questions()
    results, passed, confident_wrong, clarifies = [], 0, 0, 0
    for case in cases:
        result = engine.ask(case["question"])
        expect = case.get("expect") or "rows"
        outcome = result.get("outcome", "")
        intent = str(result.get("intent", ""))
        clarified = outcome in ("clarify", "ambiguous", "out_of_scope",
                                "greeting", "blocked_sensitive") \
            or intent == "clarify" or not result.get("sql")
        if clarified:
            clarifies += 1
        if expect in ("clarify", "no_sql"):
            ok = clarified and not result.get("rows")
        elif case.get("gold_sql"):
            try:
                _, gold_rows = adapter.execute_readonly(
                    case["gold_sql"], 1000,
                    getattr(config, "query_timeout_seconds", 30)
                    if config else 30)
            except Exception as exc:  # gold SQL itself broken: case fails loud
                gold_rows, ok = None, False
                log.warning("gold SQL failed %r: %s", case["question"], exc)
            else:
                ok = bool(result.get("sql")) and \
                    _norm_rows(result.get("rows")) == _norm_rows(gold_rows)
        else:
            ok = bool(result.get("sql")) and outcome == "answered"
        confidence = float(result.get("confidence") or 0)
        if not ok and result.get("sql") and confidence >= CONFIDENT:
            confident_wrong += 1
        passed += int(ok)
        results.append({"question": case["question"], "expect": expect,
                        "passed": ok, "outcome": outcome,
                        "confidence": confidence,
                        "sql": result.get("sql")})
    total = len(cases)
    report = {
        "tenant_id": getattr(store, "tenant_id", "default"),
        "total": total, "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "confident_wrong": confident_wrong,
        "confident_wrong_rate": round(confident_wrong / total, 4) if total else 0.0,
        "clarify_rate": round(clarifies / total, 4) if total else 0.0,
        "gate": gate,
        "gate_passed": bool(total) and (passed / total) >= gate,
        "results": results,
    }
    store.record_accuracy(report)
    return report


def dashboard(store) -> dict:
    """Latest accuracy + history + live question-log mix for a tenant."""
    history = store.accuracy_history()
    return {"tenant_id": getattr(store, "tenant_id", "default"),
            "latest": history[0] if history else None,
            "history": history,
            "golden_questions": len(store.golden_questions()),
            "question_analytics": store.question_analytics()}
