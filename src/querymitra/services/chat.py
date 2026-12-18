"""Chat engine: intent router -> retrieval -> generation -> guardrails -> execution."""
import re
import time
from dataclasses import asdict

from querymitra.adapters.llm_common import SYSTEM_PROMPT
from querymitra.config import AppConfig
from querymitra.domain.models import Intent
from querymitra.services import (critic, entity_link, guardrails, insights,
                                  metrics as metric_svc, planner, retrieval, router,
                                  scope as scope_svc, tokens)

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
    def __init__(self, adapter, store, llm, config: AppConfig, embedder=None,
                 escalation_llm=None):
        self.adapter, self.store, self.llm, self.config = adapter, store, llm, config
        self.embedder = embedder
        self.escalation_llm = escalation_llm

    def ask(self, question: str, session_id: str = "", role: str | None = None) -> dict:
        started = time.time()
        cfg = self.config
        role = role or str(cfg.ai_flag("default_role", "analyst"))
        language = "en"
        if cfg.ai_flag("multilingual", True):
            question, language = entity_link.normalise_question(question)
        followup = False
        if session_id and cfg.ai_flag("conversation_memory", True):
            question, followup = planner.resolve_followup(
                question, self.store.conversation(session_id, limit=1))
        catalog = self.store.load_catalog()
        if catalog is None:
            return self._finish(question, Intent.CLARIFY, None,
                                "No database catalog yet — run Run All first.",
                                [], [], None, [], started, scope="ambiguous",
                                outcome="clarify", session_id=session_id)
        glossary = self.store.load_glossary()
        catalog_version = self.store.catalog_version()
        # SCOPE GUARD: before cache, LLM or any DB query. Greetings and
        # out-of-scope questions (weather, news, general knowledge, unrelated
        # coding) get a polite redirect and never touch the database.
        scope = {"scope": "in_scope", "score": 1.0, "reason": "scope guard off"}
        if cfg.scope_flag("enabled", True) and not followup:
            scope = scope_svc.classify(
                question, catalog, glossary, self.store.load_metrics(),
                threshold=float(cfg.scope_flag("relevance_threshold", 0.2)))
            if scope["scope"] != "in_scope":
                outcome = {"greeting": "greeting", "out_of_scope": "out_of_scope",
                           "ambiguous": "ambiguous"}[scope["scope"]]
                return self._finish(
                    question, Intent.CLARIFY, None, scope["answer"], [], [], None,
                    [], started, scope=scope["scope"], outcome=outcome,
                    scope_score=scope["score"], scope_reason=scope["reason"],
                    session_id=session_id, catalog_version=catalog_version,
                    live=False, cached=False)
        cache_key = router.cache_key(question, getattr(self.adapter, "name", ""),
                                     role, catalog_version)
        ttl = int(cfg.ai_flag("cache_ttl_seconds", 3600))
        if cfg.ai_flag("semantic_cache", True) and ttl > 0 and not followup:
            cached = self.store.cache_get(cache_key, ttl)
            if cached:
                out = {**cached, "cached": True, "live": False,
                       "catalog_version": catalog_version,
                       "latency_ms": round((time.time() - started) * 1000)}
                self._log(question, out, started, session_id, catalog_version,
                          outcome="cached")
                return out
        intent = route_intent(question)
        if intent is Intent.METADATA:
            answer = "Tables: " + ", ".join(
                f"{t.name} ({len(t.columns)} columns)" for t in catalog.tables)
            return self._finish(question, intent, None, answer, [], [], None, [], started,
                                scope="in_scope", outcome="answered",
                                session_id=session_id,
                                catalog_version=catalog_version, live=False)
        tables = retrieval.link_schema(question, catalog, glossary, self.config.top_k_tables,
                                       embedder=self.embedder)
        grounded = retrieval.ground_values(question, tables)
        entities = []
        if cfg.ai_flag("entity_linking", True):
            entities = entity_link.link_entities(question, tables, glossary)
            known = {(g["table"], g["column"], g["value"]) for g in grounded}
            grounded += [e for e in entities if e["table"]
                         and (e["table"], e["column"], e["value"]) not in known]
        matched_metrics = metric_svc.match_metrics(question, self.store.load_metrics()) \
            if cfg.ai_flag("metrics", True) else []
        plan = planner.plan_question(question, tables, matched_metrics) \
            if cfg.ai_flag("planner", True) else None
        examples = retrieval.retrieve_examples(question, self.store.examples(),
                                               self.config.top_k_examples,
                                               embedder=self.embedder)
        if cfg.scope_flag("log_questions", True):
            seen = {e["question"].lower() for e in examples}
            for past in self.store.similar_questions(
                    question, int(cfg.scope_flag("similar_questions", 3))):
                if past["question"].lower() not in seen:
                    examples.append({"question": past["question"], "sql": past["sql"],
                                     "source": "question_log", "table": ""})
        sections = {
            "schema": "SCHEMA:\n" + retrieval.schema_prompt(tables, catalog, glossary),
            "glossary": ("GROUNDED VALUES: " + "; ".join(
                f"{g['table']}.{g['column']} = '{g['value']}'" for g in grounded))
                if grounded else "",
            "metrics": metric_svc.metric_prompt(matched_metrics),
            "examples": "\n\n".join(
                f"EXAMPLE Q: {e['question']}\nEXAMPLE SQL: {e['sql']}"
                for e in examples),
            "history": planner.plan_prompt(plan) if plan else "",
            "question": f"INTENT: {intent.value}\n"
                        f"DIALECT: {getattr(self.adapter, 'dialect', 'ansi')}\n"
                        f"QUESTION: {question}",
        }
        prompt, token_usage = tokens.TokenBudget(cfg).assemble(sections)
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
                                "Try rephrasing or naming the table.", [], [], None, [],
                                started, scope="in_scope", outcome="error",
                                session_id=session_id,
                                catalog_version=catalog_version, live=False)
        verdict = {"ok": True, "issues": [], "warnings": []}
        if cfg.ai_flag("critic", True) and result.sql:
            verdict = critic.verify_sql(result.sql, question, catalog, matched_metrics)
            if not verdict["ok"]:
                try:
                    fixed = self.llm.generate_sql(
                        SYSTEM_PROMPT, prompt + "\nCRITIC ISSUES: "
                        + "; ".join(verdict["issues"]) + "\nReturn corrected JSON only.")
                    fixed = self._with_sql(fixed, guardrails.validate_sql(fixed.sql))
                    new_verdict = critic.verify_sql(fixed.sql, question, catalog,
                                                    matched_metrics)
                    if new_verdict["ok"] or len(new_verdict["issues"]) < len(verdict["issues"]):
                        result, verdict = fixed, new_verdict
                except Exception:
                    pass
        escalated = False
        if self.escalation_llm is not None and router.should_escalate(
                result.confidence, verdict["ok"], cfg):
            try:
                bigger = self.escalation_llm.generate_sql(SYSTEM_PROMPT, prompt)
                bigger = self._with_sql(bigger, guardrails.validate_sql(bigger.sql))
                if bigger.confidence >= result.confidence:
                    result, escalated = bigger, True
                    verdict = critic.verify_sql(result.sql, question, catalog,
                                                matched_metrics)
            except Exception:
                pass
        if intent is not Intent.ANSWER:
            result = self._with_intent(result, intent)
        warnings = guardrails.ocient_warnings(result.sql or "", catalog) + verdict["warnings"]
        columns, rows = [], []
        live = False
        if result.sql and result.intent is not Intent.SQL_ONLY:
            guard = guardrails.huge_table_guard(result.sql, catalog, cfg)
            warnings += guard["warnings"]
            if not guard["ok"]:
                return self._finish(
                    question, Intent.CLARIFY, result.sql,
                    "I didn't run that query: " + " ".join(guard["issues"]),
                    [], [], None, warnings, started, scope="in_scope",
                    outcome="blocked_guard", session_id=session_id,
                    catalog_version=catalog_version, live=False,
                    explanation=result.explanation, confidence=result.confidence)
            gate = guardrails.explain_gate(self.adapter, result.sql, cfg)
            warnings += gate["warnings"]
            if not gate["ok"]:
                return self._finish(
                    question, Intent.CLARIFY, result.sql,
                    "I didn't run that query: " + " ".join(gate["issues"]),
                    [], [], None, warnings, started, scope="in_scope",
                    outcome="blocked_cost", session_id=session_id,
                    catalog_version=catalog_version, live=False,
                    explanation=result.explanation, confidence=result.confidence)
            sql = guardrails.apply_limit(result.sql, self.config.row_limit,
                                        getattr(self.adapter, 'dialect', 'ansi'))
            live = True  # executed against the live DB at ask time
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
        rows = [list(r) for r in rows]
        masked = []
        if cfg.ai_flag("privacy_masking", True):
            rows, masked = critic.mask_rows(columns, rows, role, catalog)
            if masked:
                warnings.append(f"PII masked for role '{role}': {', '.join(masked)}")
        chart = asdict(result.chart) if result.chart else None
        if cfg.ai_flag("chart_recommender", True):
            chart = insights.recommend_chart(columns, rows, result.intent.value,
                                             question) or chart
        chart = chart or self._auto_chart(result, columns, rows)
        if chart and chart.get("chart_type") == "bar" and columns and any(
                w in columns[0].lower() for w in ("date", "ts", "time", "month", "day", "year")):
            chart["chart_type"] = "line"
        narration = insights.narrate(columns, rows, result.intent.value) \
            if cfg.ai_flag("insights", True) else {"insights": [], "followups": []}
        threshold = float(cfg.ai_flag("confidence_threshold", 0.55))
        queued = None
        if cfg.ai_flag("active_learning", True) and result.confidence < threshold:
            queued = self.store.queue_active_learning(
                question, result.sql, result.confidence,
                "low confidence" + ("" if verdict["ok"] else "; critic: "
                                    + "; ".join(verdict["issues"])))
        out = self._finish(question, result.intent, result.sql, answer, columns,
                           rows, chart, warnings, started,
                           explanation=result.explanation,
                           confidence=result.confidence,
                           assumptions=result.assumptions,
                           insights=narration["insights"],
                           followups=narration["followups"],
                           plan=plan, critic=verdict, entities=entities,
                           metrics=[m["name"] for m in matched_metrics],
                           language=language, followup=followup,
                           escalated=escalated, active_learning_id=queued,
                           masked_columns=masked, token_usage=token_usage,
                           scope='in_scope', outcome='answered',
                           scope_score=scope.get('score'),
                           session_id=session_id,
                           catalog_version=catalog_version,
                           live=live, cached=False)
        if session_id and cfg.ai_flag("conversation_memory", True):
            self.store.add_turn(session_id, question, result.sql, answer)
        if cfg.ai_flag("semantic_cache", True) and result.confidence >= threshold:
            self.store.cache_put(cache_key, question, out)
        return out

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

    def _log(self, question, out, started, session_id, catalog_version,
             outcome=None) -> None:
        if not self.config.scope_flag("log_questions", True):
            return
        q, sql = question, out.get("sql")
        if self.config.scope_flag("redact_literals", False):
            from querymitra.services.history_mining import parameterise
            q, sql = parameterise(q), parameterise(sql) if sql else sql
        self.store.add_history(
            q, out.get("intent", ""), sql, out.get("answer", ""),
            scope=out.get("scope", ""), outcome=outcome or out.get("outcome", ""),
            latency_ms=out.get("latency_ms",
                               round((time.time() - started) * 1000)),
            session_id=session_id, catalog_version=catalog_version)

    def _finish(self, question, intent, sql, answer, columns, rows, chart, warnings,
                started, **extra) -> dict:
        out = {"intent": intent.value, "sql": sql, "answer": answer,
               "columns": columns, "rows": rows, "chart": chart,
               "warnings": warnings,
               "latency_ms": round((time.time() - started) * 1000), **extra}
        self._log(question, out, started, extra.get("session_id", ""),
                  extra.get("catalog_version", 0))
        return out
