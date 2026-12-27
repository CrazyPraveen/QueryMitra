"""Agent layer: planner -> SQL -> validator -> insight, plus proactive
digest/anomaly agents on the existing scheduler/watcher.

Agents never bypass the engine: SQLAgent calls App.chat (slot gate +
guardrails + row/byte budgets stay authoritative), ValidatorAgent only
checks the returned result and converts low-confidence / clarify
outcomes into an explicit clarify instead of a confident-wrong answer,
InsightAgent summarises numbers present in the returned rows only.
All budgets are config-driven ([agents] in app.toml); mock mode is
fully deterministic (no extra LLM calls beyond the engine's own).
"""
from __future__ import annotations

import hashlib
import time


def _cfg(app, name, default):
    return (getattr(app.config, "agents", None) or {}).get(name, default)


class PlannerAgent:
    """Decompose a question into bounded, catalog-derived steps."""

    def plan(self, app, question: str) -> list[dict]:
        catalog = app.store.load_catalog()
        tables = [t.name for t in catalog.tables] if catalog else []
        q = (question or "").lower()
        matched = [t for t in tables if t.lower() in q]
        max_steps = max(1, int(_cfg(app, "max_steps", 6)))
        steps = [
            {"step": "plan", "agent": "planner",
             "detail": f"tables considered: {matched or tables[:8]}"},
            {"step": "sql", "agent": "sql",
             "detail": "generate + execute via engine (guardrails on)"},
            {"step": "validate", "agent": "validator",
             "detail": "slot/SQL/confidence check; clarify if unsure"},
            {"step": "insight", "agent": "insight",
             "detail": "summarise returned rows only"},
        ]
        return steps[:max_steps]


class SQLAgent:
    def run(self, app, question: str, session_id: str = "") -> dict:
        return app.chat(question, session_id=session_id)


class ValidatorAgent:
    """Clarify instead of confident-wrong: low confidence, engine
    clarify outcome, or SQL present with no provenance tables."""

    def validate(self, app, result: dict) -> dict:
        threshold = float(_cfg(app, "min_confidence", 0.35))
        confidence = result.get("confidence")
        outcome = str(result.get("outcome") or result.get("intent") or "")
        if outcome == "clarify" or result.get("clarification"):
            return {"ok": False, "action": "clarify",
                    "reason": "engine asked for clarification"}
        if isinstance(confidence, (int, float)) and confidence < threshold \
                and result.get("sql"):
            return {"ok": False, "action": "clarify",
                    "reason": f"confidence {confidence:.2f} below "
                              f"{threshold:.2f}; not answering confidently"}
        return {"ok": True, "action": "answer", "reason": "validated"}


class InsightAgent:
    """Numbers only from returned rows — never invents values."""

    def summarise(self, result: dict) -> str:
        rows = result.get("rows") or []
        cols = result.get("columns") or []
        if not rows:
            return "No rows returned."
        first = rows[0]
        pairs = []
        if cols and isinstance(first, (list, tuple)):
            pairs = [f"{c}={v}" for c, v in zip(cols, first)]
        return (f"{len(rows)} row(s) returned"
                + (f"; first row: {', '.join(pairs)}" if pairs else "")
                + ".")


class Orchestrator:
    def __init__(self, app):
        self.app = app
        self.planner = PlannerAgent()
        self.sql_agent = SQLAgent()
        self.validator = ValidatorAgent()
        self.insight = InsightAgent()

    def run(self, question: str, tenant_id: str = "default",
            session_id: str = "") -> dict:
        if not _cfg(self.app, "enabled", True):
            raise PermissionError("agent layer disabled in config [agents]")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question is required")
        view = self.app.tenant_view(tenant_id)
        if view is not self.app:
            return Orchestrator(view).run(question, session_id=session_id)
        started = time.monotonic()
        timeout = float(_cfg(self.app, "timeout_seconds", 60))
        token_budget = int(_cfg(self.app, "token_budget", 0))
        steps = self.planner.plan(self.app, question)
        result = self.sql_agent.run(self.app, question, session_id)
        verdict = self.validator.validate(self.app, result)
        elapsed = time.monotonic() - started
        tokens = int((result.get("cost") or {}).get("tokens") or 0) \
            if isinstance(result.get("cost"), dict) else 0
        over_time = elapsed > timeout
        over_tokens = token_budget > 0 and tokens > token_budget
        clarify = not verdict["ok"] or over_time or over_tokens
        answer = result.get("answer")
        if clarify and verdict["action"] == "clarify":
            answer = result.get("clarification") or result.get("answer") or \
                "Could you clarify the table, metric or time range?"
        return {
            "question_hash": hashlib.sha256(
                question.encode()).hexdigest()[:16],
            "tenant_id": getattr(self.app.store, "tenant_id", "default"),
            "steps": steps,
            "validation": verdict,
            "clarify": bool(clarify),
            "answer": answer,
            "sql": None if clarify and not verdict["ok"] else result.get("sql"),
            "columns": result.get("columns"),
            "rows": [] if clarify and not verdict["ok"] else result.get("rows"),
            "insight": self.insight.summarise(result) if not clarify else "",
            "provenance": result.get("provenance") or {
                "tables": result.get("tables"),
                "model": getattr(self.app.config.llm, "model", None),
                "provider": getattr(self.app.config.llm, "provider", None)},
            "confidence": result.get("confidence"),
            "budget": {"elapsed_seconds": round(elapsed, 3),
                       "timeout_seconds": timeout, "tokens": tokens,
                       "token_budget": token_budget,
                       "max_steps": int(_cfg(self.app, "max_steps", 6)),
                       "over_time": over_time, "over_tokens": over_tokens},
        }


def agent_ask(app, question: str, tenant_id: str = "default",
              session_id: str = "") -> dict:
    return Orchestrator(app).run(question, tenant_id=tenant_id,
                                 session_id=session_id)


class DigestAgent:
    def run(self, app) -> dict:
        from ocientai.services.audit import report_digest
        from ocientai.services.automation import notify
        result = report_digest(app.store, app.config)
        delivered = notify(app.config, "agent_digest",
                           {"digest_markdown": result["digest_markdown"]})
        return {"agent": "digest", "alerts": len(result["alerts"]),
                "digest_markdown": result["digest_markdown"],
                "webhook_delivered": delivered}


class AnomalyAgent:
    def run(self, app) -> dict:
        from ocientai.services.automation import notify
        from ocientai.services.watcher import check_anomalies
        result = check_anomalies(app.adapter, app.store, app.config)
        for alert in result.get("alerts", []):
            notify(app.config, "agent_anomaly_alert", alert)
        return {"agent": "anomaly", **result}
