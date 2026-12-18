"""Chat engine: intent router -> retrieval -> generation -> guardrails -> execution."""
import re
import time
from dataclasses import asdict

from querymitra.adapters.llm_common import SYSTEM_PROMPT
from querymitra.config import AppConfig
from querymitra.domain.models import Intent
from querymitra.core.logging_setup import get_logger
from querymitra.services import (audit, critic, entity_link, future, guardrails, insights,
                                  metrics as metric_svc, planner, retrieval, router,
                                  scope as scope_svc, tokens)
log = get_logger('chat')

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
        sensitive = audit.detect_sensitive_literals(question)
        if sensitive["found"]:
            return self._finish(
                sensitive["redacted_question"], Intent.CLARIFY, None,
                "I detected a possible secret (" + ", ".join(sensitive["found"])
                + ") in your question and did not run anything. "
                "Never paste passwords, keys or card numbers into chat; "
                "rotate that secret if it was real.",
                [], [], None, [], started, scope="out_of_scope",
                outcome="blocked_sensitive", session_id=session_id, live=False)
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
            "examples": future.wrap_untrusted("examples", "\n\n".join(
                f"EXAMPLE Q: {e['question']}\nEXAMPLE SQL: {e['sql']}"
                for e in examples)) if cfg.future_flag("injection_defence", True)
                else "\n\n".join(
                f"EXAMPLE Q: {e['question']}\nEXAMPLE SQL: {e['sql']}"
                for e in examples),
            "history": planner.plan_prompt(plan) if plan else "",
            "question": f"INTENT: {intent.value}\n"
                        f"DIALECT: {getattr(self.adapter, 'dialect', 'ansi')}\n"
                        f"QUESTION: {question}",
        }
        prompt, token_usage = tokens.TokenBudget(cfg).assemble(sections)
        result, error = self._generate_with_correction(prompt)
        degraded = ""
        if result is None and cfg.future_flag("offline_mode", True):
            template = future.offline_template_sql(question, catalog)
            if template:
                from querymitra.domain.models import SqlResult
                result = SqlResult(intent=Intent(template["intent"]),
                                   sql=template["sql"],
                                   explanation="Offline template answer "
                                               "(LLM unreachable).",
                                   confidence=0.6)
                degraded = "llm_unreachable_template"
        if result is None:
            return self._finish(question, Intent.CLARIFY, None,
                                f"I could not generate a valid query ({error}). "
                                "Try rephrasing or naming the table.", [], [], None, [],
                                started, scope="in_scope", outcome="error",
                                session_id=session_id,
                                catalog_version=catalog_version, live=False)
        result, verdict = self._critic_round(result, question, catalog,
                                             matched_metrics, prompt)
        if cfg.future_flag("ast_verification", True) and result.sql:
            ast = future.verify_ast(result.sql, catalog, matched_metrics)
            verdict = {"ok": verdict["ok"] and ast["ok"],
                       "issues": verdict["issues"] + ast["issues"],
                       "warnings": verdict["warnings"] + ast["warnings"],
                       "ast": ast}
        calibrated = future.calibrated_confidence(
            result.confidence, critic_ok=verdict["ok"],
            critic_issues=len(verdict["issues"]),
            scope_score=scope.get("score", 1.0), grounded=len(grounded))
        if cfg.future_flag("calibrated_confidence", True) and future.should_abstain(
                calibrated["score"],
                float(cfg.future_flag("abstain_threshold", 0.35))) \
                and result.intent is not Intent.SQL_ONLY:
            return self._finish(
                question, Intent.CLARIFY, result.sql,
                "I'm not confident enough in that query to run it "
                f"(calibrated confidence {calibrated['score']:.2f}). "
                "Please clarify the table, metric or time range.",
                [], [], None, verdict["warnings"], started, scope="in_scope",
                outcome="abstained", session_id=session_id,
                catalog_version=catalog_version, live=False,
                confidence=result.confidence, calibrated_confidence=calibrated,
                provenance=future.provenance(
                    result.sql, catalog, model=cfg.llm.model,
                    provider=cfg.llm.provider,
                    catalog_version=catalog_version,
                    adapter=getattr(self.adapter, "name", "")))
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
        if cfg.future_flag("fairness_check", True):
            warnings += future.fairness_warnings(result.sql or "", question)
        access = audit.column_access_check(result.sql or "", role, cfg)
        if not access["ok"] and result.intent is not Intent.SQL_ONLY:
            return self._finish(
                question, Intent.CLARIFY, result.sql,
                "Blocked by column access policy for role '" + role + "': "
                + ", ".join(access["blocked"]),
                [], [], None, warnings, started, scope="in_scope",
                outcome="blocked_column_access", session_id=session_id,
                catalog_version=catalog_version, live=False,
                confidence=result.confidence)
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
        if cfg.future_flag("differential_privacy", False):
            rows, dp_notes = future.apply_dp(
                columns, rows, float(cfg.future_flag("dp_epsilon", 1.0)),
                int(cfg.future_flag("dp_min_cell", 5)))
            warnings += dp_notes
        forecast = {}
        if cfg.future_flag("forecast", True) and len(columns) >= 2 and len(rows) >= 4:
            labels = [r[0] for r in rows]
            values = [r[1] for r in rows if isinstance(r[1], (int, float))]
            if len(values) == len(rows):
                forecast = {"forecast": future.forecast_series(labels, values),
                            "period_comparison": future.period_comparison(values),
                            "anomalies": future.anomaly_explanation(labels, values)}
        narration = insights.narrate(columns, rows, result.intent.value) \
            if cfg.ai_flag("insights", True) else {"insights": [], "followups": []}
        output_check = audit.verify_narration_numbers(
            [answer] + narration["insights"], rows)
        if not output_check["ok"]:
            narration = {"insights": [], "followups": narration["followups"]}
            warnings.append("output guardrail removed narration with numbers "
                            "not present in result rows: "
                            + ", ".join(map(str, output_check["invented_numbers"])))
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
                           live=live, cached=False,
                           calibrated_confidence=calibrated,
                           forecast=forecast, degraded=degraded,
                           output_guardrail=output_check,
                           canary=future.canary_resolve(cfg, session_id),
                           provenance=future.provenance(
                               result.sql, catalog, model=cfg.llm.model,
                               provider=cfg.llm.provider,
                               catalog_version=catalog_version,
                               row_count=len(rows), columns=columns,
                               adapter=getattr(self.adapter, "name", ""))
                           if cfg.future_flag("provenance", True) else None,
                           cost=future.cost_accounting(
                               latency_ms=round((time.time() - started) * 1000),
                               tokens=token_usage.get("total", 0)
                               if isinstance(token_usage, dict) else 0,
                               rows=len(rows), model=cfg.llm.model,
                               budget={"max_tokens": cfg.future_flag("budget_max_tokens", 0),
                                       "max_co2_grams": cfg.future_flag("budget_max_co2_grams", 0),
                                       "max_latency_ms": cfg.future_flag("budget_max_latency_ms", 0)})
                           if cfg.future_flag("cost_accounting", True) else None)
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

    def _generate_with_correction(self, prompt: str):
        """Generate SQL, feeding validation errors back for self-correction."""
        result, error = None, None
        for _attempt in range(self.config.self_correction_retries + 1):
            try:
                result = self.llm.generate_sql(SYSTEM_PROMPT, prompt)
                if result.sql:
                    result = self._with_sql(result, guardrails.validate_sql(result.sql))
                break
            except Exception as exc:
                log.warning("generation attempt failed: %s", exc)
                error = str(exc)
                prompt += f"\nPREVIOUS ATTEMPT FAILED: {error}\nReturn corrected JSON only."
                result = None
        return result, error

    def _critic_round(self, result, question, catalog, matched_metrics, prompt):
        """Verify SQL with the critic; one correction attempt if it fails."""
        verdict = {"ok": True, "issues": [], "warnings": []}
        if not (self.config.ai_flag("critic", True) and result.sql):
            return result, verdict
        verdict = critic.verify_sql(result.sql, question, catalog, matched_metrics)
        if verdict["ok"]:
            return result, verdict
        try:
            fixed = self.llm.generate_sql(
                SYSTEM_PROMPT, prompt + "\nCRITIC ISSUES: "
                + "; ".join(verdict["issues"]) + "\nReturn corrected JSON only.")
            fixed = self._with_sql(fixed, guardrails.validate_sql(fixed.sql))
            new_verdict = critic.verify_sql(fixed.sql, question, catalog, matched_metrics)
            if new_verdict["ok"] or len(new_verdict["issues"]) < len(verdict["issues"]):
                return fixed, new_verdict
        except Exception as exc:
            log.warning("critic correction failed, keeping original SQL: %s", exc)
        return result, verdict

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
