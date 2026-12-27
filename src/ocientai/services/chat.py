"""Chat engine: intent router -> retrieval -> generation -> guardrails -> execution."""
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ocientai.adapters.llm_common import system_prompt
from ocientai.config import AppConfig
from ocientai.domain.catalog import Catalog
from ocientai.domain.models import Intent, SqlResult
from ocientai.core.logging_setup import get_logger
from ocientai.services import (audit, critic, entity_link, future, guardrails, improvements, insights,
                                  metrics as metric_svc, planner, retrieval, router,
                                  scope as scope_svc, tokens, understanding as understanding_svc)
log = get_logger('chat')

def route_intent(question: str, tenant_id: str = "") -> Intent:
    """Intent keywords from config/intent.toml (hot-reloaded,
    per-tenant override). First pattern match wins."""
    from ocientai.services.rules_config import load_rules
    for entry in load_rules("intent", tenant_id).get("patterns", []):
        try:
            intent = Intent(entry["intent"])
        except (KeyError, ValueError):
            continue
        if re.search(entry.get("pattern_regex", ""), question, re.I):
            return intent
    return Intent.ANSWER


@dataclass
class _AskContext:
    """Mutable state threaded through the ``ask`` pipeline stages."""
    question: str
    session_id: str = ""
    role: str = "owner"
    started: float = field(default_factory=time.time)
    language: str = "en"
    followup: bool = False
    catalog: Catalog | None = None
    glossary: list[Any] = field(default_factory=list)
    catalog_version: Any = None
    scope: dict[str, Any] = field(
        default_factory=lambda: {"scope": "in_scope", "score": 1.0,
                                 "reason": "scope guard off"})
    cache_key: str = ""
    intent: Intent = Intent.ANSWER
    tables: list[Any] = field(default_factory=list)
    grounded: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    matched_metrics: list[dict[str, Any]] = field(default_factory=list)
    plan: Any = None
    examples: list[dict[str, Any]] = field(default_factory=list)
    prompt: str = ""
    token_usage: Any = None
    result: SqlResult | None = None
    verdict: dict[str, Any] = field(
        default_factory=lambda: {"ok": True, "issues": [], "warnings": []})
    calibrated: dict[str, Any] = field(default_factory=dict)
    degraded: str = ""
    escalated: bool = False
    warnings: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[Any] = field(default_factory=list)
    live: bool = False
    understanding: Any = None
    security: dict[str, Any] = field(default_factory=dict)
    followup_sql: str = ""
    followup_chart: str = ""
    followup_explanation: str = ""
    followup_slots: dict[str, Any] = field(default_factory=dict)
    history_prev: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    raw_question: str = ""
    decision: dict[str, Any] = field(default_factory=dict)
    llm_only: bool = False
    llm_understanding_dropped: list[str] = field(default_factory=list)



# Minimal structured-output instruction for the LLM-only ablation.
# Deliberately NOT config/prompts.toml: that file is one of the rule
# layers being ablated.  Safety does not depend on this text --
# guardrails.validate_sql (read-only SELECT/WITH), huge-table/access
# guards and slot validation still run on whatever the LLM returns.
LLM_ONLY_SYSTEM_PROMPT = (
    "You are a text-to-SQL engine. Answer using ONLY the SCHEMA in "
    "the user message; never invent tables or columns. Return ONLY "
    "one JSON object, no markdown: {\"intent\": \"answer|chart|table|"
    "sql_only|clarify\", \"sql\": \"<one read-only SELECT or WITH "
    "query in the stated DIALECT, or null>\", \"explanation\": \"...\", "
    "\"assumptions\": [], \"chart\": null or {\"chart_type\": "
    "\"bar|line|pie\", \"x\": \"...\", \"y\": \"...\", \"title\": \"...\"}, "
    "\"confidence\": 0.0-1.0, \"understanding\": {\"operation\": "
    "\"count|sum|avg|min|max|list|histogram|distinct_values|complex\", "
    "\"entity_table\": \"...\", \"measure_table\": \"...\", "
    "\"measure_column\": \"...\", \"dimension_table\": \"...\", "
    "\"dimension_column\": \"...\", \"filters\": [{\"table\": \"...\", "
    "\"column\": \"...\", \"op\": \"=|!=|>|<|>=|<=|in|not in\", "
    "\"value\": \"...\"}], \"granularity\": \"day|week|month|quarter|"
    "year|\", \"sort\": \"desc|asc|\", \"limit\": null}}. The "
    "understanding must declare every table, measure, grouping and "
    "filter your SQL uses; it is validated against the catalog and "
    "the SQL. If the question is unrelated to the schema, asks to "
    "change/delete data, or is too ambiguous to answer safely, use "
    "intent \"clarify\" with sql null and explain why. Never emit "
    "INSERT/UPDATE/DELETE/DDL."
)


def _metadata_answer(question: str, catalog) -> str:
    """Catalog-derived metadata answer: a named table gets its
    columns (type, PK/FK); a bare schema/columns ask gets every
    table with its columns; a tables ask lists tables + counts."""
    text = " " + re.sub(r"[^a-z0-9 ]", " ", (question or "").lower()) + " "
    text = re.sub(r"\s+", " ", text)
    def singular(w):
        return w[:-3] + "y" if w.endswith("ies") else \
            w[:-1] if w.endswith("s") and not w.endswith("ss") else w
    named = None
    for table in catalog.tables:
        forms = {table.name.replace("_", " "),
                 singular(table.name).replace("_", " "),
                 table.name.replace("_", "")}
        forms.update(singular(p) for p in table.name.split("_")
                     if len(p) > 3)
        if any(f" {f} " in text for f in forms):
            named = table
            break
    fk = {(j.left_table, j.left_column): f"{j.right_table}.{j.right_column}"
          for j in catalog.joins or []}
    fk.update({(j.right_table, j.right_column):
               f"{j.left_table}.{j.left_column}"
               for j in catalog.joins or []})
    def describe(table):
        cols = []
        for col in table.columns:
            bits = [col.name, f"({col.data_type or '?'})"]
            if col.is_primary_key:
                bits.append("PK")
            ref = fk.get((table.name, col.name))
            if ref:
                bits.append(f"FK->{ref}")
            cols.append(" ".join(bits))
        rows = (f", {table.row_count:,} rows"
                if table.row_count is not None else "")
        return f"{table.name} ({len(table.columns)} columns{rows}): " \
            + ", ".join(cols)
    wants_columns = bool(re.search(
        r"\b(columns?|schema|describe|fields?)\b", text))
    if named is not None and wants_columns:
        return describe(named)
    if wants_columns:
        return "Schema:\n" + "\n".join(
            describe(t) for t in catalog.tables[:20])
    return "Tables: " + ", ".join(
        f"{t.name} ({len(t.columns)} columns"
        + (f", {t.row_count:,} rows" if t.row_count is not None else "")
        + ")" for t in catalog.tables)


class ChatEngine:
    def __init__(self, adapter: Any, store: Any, llm: Any, config: AppConfig,
                 embedder: Any = None, escalation_llm: Any = None) -> None:
        self.adapter, self.store, self.llm, self.config = adapter, store, llm, config
        self.embedder = embedder
        self.escalation_llm = escalation_llm
        # distributed semantic cache (memory default, Redis config-gated);
        # keys are tenant-scoped so tenants never share cached answers
        from ocientai.services.distcache import make_cache
        self.dist_cache = make_cache(config)
        self.tenant_id = getattr(store, "tenant_id", "default")

    def ask(self, question: str, session_id: str = "", role: str | None = None) -> dict:
        ctx = _AskContext(
            question=question, session_id=session_id,
            role=role or str(self.config.ai_flag("default_role", "owner")),
            llm_only=self._llm_only())
        out = None
        for stage in (self._stage_prepare, self._stage_cache,
                      self._stage_metadata, self._stage_retrieve,
                      self._stage_prompt, self._stage_generate,
                      self._stage_execute):
            early = stage(ctx)
            if early is not None:
                out = early
                break
        if out is None:
            out = self._stage_present(ctx)
        if "conversation_decision" not in out and ctx.decision:
            out["conversation_decision"] = ctx.decision
        # universal scope-guard observability: route + handler on
        # every answer (config/scope.toml [[route]])
        if "route" not in out:
            if ctx.llm_only:
                out["route"] = "llm_only"
                out["handler"] = "llm"
            else:
                from ocientai.services import scope as _scope
                _route = _scope.route_category(
                    question, self.tenant_id,
                    operation=getattr(ctx.understanding, "operation", "")
                    if ctx.understanding else "")
                out["route"] = _route["category"]
                out["handler"] = _route["handler"]
        out["llm_only"] = ctx.llm_only
        out["mode"] = "llm_only_ablation" if ctx.llm_only else "full"
        if ctx.llm_only and self.config.llm.provider == "mock":
            # The mock provider is itself a rule engine: ablation on
            # mock measures the mock, not an LLM.  Say so on every
            # answer so a mock run is never read as LLM evidence.
            out.setdefault("warnings", []).append(
                "LLM-only ablation with mock provider: no real LLM "
                "is connected, so this does not measure LLM SQL "
                "generation. Set a real OA_LLM_PROVIDER/model.")
        return out

    def _llm_only(self) -> bool:
        """Ablation switch: OA_LLM_ONLY env wins live, else the
        [ablation] llm_only config value. Default off."""
        from ocientai.config import llm_only_from_env
        return llm_only_from_env(
            bool(getattr(self.config, "llm_only", False)))

    def _system_prompt(self, ctx: _AskContext) -> str:
        return (LLM_ONLY_SYSTEM_PROMPT if ctx.llm_only
                else system_prompt(self.tenant_id))

    # --- pipeline stages (each returns an early-exit dict or None) ---
    def _prepare_normalise_sensitive(self, ctx: _AskContext) -> dict | None:
        cfg = self.config
        ctx.question = entity_link.normalise_whitespace(ctx.question)
        if cfg.ai_flag("multilingual", True) and not ctx.llm_only:
            ctx.question, ctx.language = entity_link.normalise_question(ctx.question, self.tenant_id)
        sensitive = audit.detect_sensitive_literals(ctx.question)
        if sensitive["found"]:
            return self._finish(
                sensitive["redacted_question"], Intent.CLARIFY, None,
                "I detected a possible secret (" + ", ".join(sensitive["found"])
                + ") in your question and did not run anything. "
                "Never paste passwords, keys or card numbers into chat; "
                "rotate that secret if it was real.",
                [], [], None, [], ctx.started, scope="out_of_scope",
                outcome="blocked_sensitive", session_id=ctx.session_id, live=False)
        return None

    def _prepare_load_catalog(self, ctx: _AskContext) -> dict | None:
        ctx.catalog = self.store.load_catalog()
        if ctx.catalog is None:
            return self._finish(ctx.question, Intent.CLARIFY, None,
                                "No database catalog yet — run Run All first.",
                                [], [], None, [], ctx.started, scope="ambiguous",
                                outcome="clarify", session_id=ctx.session_id)
        ctx.glossary = self.store.load_glossary()
        return None

    def _remember_pending(self, ctx: _AskContext, question: str,
                          reason: str) -> None:
        """Persist a clarified/failed intended question as pending
        intent (no SQL), so the next transform turn rebuilds THAT
        question instead of transforming the stale answered anchor.
        No-op without a session/memory, for reset/metadata turns, or
        when the same pending intent is already the head turn."""
        cfg = self.config
        if ctx.llm_only:
            return  # ablation turns never seed full-mode pending intent
        question = (question or "").strip()
        if not question or not ctx.session_id or not cfg.ai_flag(
                "conversation_memory", True):
            return
        if (ctx.decision or {}).get("kind") in ("reset", "metadata"):
            return
        history = ctx.history or []
        if history:
            head_state = history[0].get("state") or {}
            if isinstance(head_state, dict) and \
                    head_state.get("pending_intent") and \
                    str(head_state.get("intended_question", "")
                        ).lower() == question.lower():
                return
        self.store.add_turn(
            ctx.session_id, question, None, "",
            state={"pending_intent": True,
                   "intended_question": question,
                   "raw_question": ctx.raw_question or question,
                   "decision": ctx.decision,
                   "reason": reason})

    def _prepare_conversation(self, ctx: _AskContext) -> dict | None:
        # Conversation memory (2-10 turn chains): load the last 10
        # turns, anchor on the most recent answered SQL turn, and
        # DECIDE follow-up (inherit slots, apply only the named
        # change) vs new question (reset every slot) vs ambiguous
        # (clarify, run nothing). One-word, suggestion-chip and
        # sentence follow-ups all go through the same decision.
        cfg = self.config
        ctx.raw_question = ctx.question
        if ctx.llm_only:
            # Ablation: no planner follow-up classification/transform.
            # Raw prior turns go into the prompt; the LLM decides.
            if ctx.session_id and cfg.ai_flag("conversation_memory", True):
                ctx.history = self.store.conversation(
                    ctx.session_id, limit=10)
            ctx.decision = {"decision": "new", "kind": "llm_only",
                            "reason": "ablation: raw history to LLM"}
            return None
        if not (ctx.session_id and cfg.ai_flag("conversation_memory", True)):
            ctx.decision = {"decision": "new", "kind": "",
                            "reason": "no session memory"}
            return None
        history = self.store.conversation(ctx.session_id, limit=10)
        ctx.history = history
        decision = planner.classify_turn(ctx.question, history,
                                         catalog=ctx.catalog,
                                         tenant_id=self.tenant_id,
                                         glossary=ctx.glossary)
        ctx.decision = {k: v for k, v in decision.items()
                        if k != "anchor"}
        anchor = decision.get("anchor") or {}
        ctx.history_prev = anchor
        if decision["decision"] == "ambiguous":
            self._remember_pending(ctx, ctx.question,
                                   "ambiguous_decision")
            return self._finish(
                ctx.question, Intent.CLARIFY, None,
                "Should that change the previous result "
                f"({anchor.get('question', '')}) or start a new "
                "question? Say e.g. 'only <value>', 'by <column>', "
                "'chart it', or ask the full new question.",
                [], [], None, [], ctx.started, scope="ambiguous",
                outcome="clarify", session_id=ctx.session_id,
                catalog_version=self.store.catalog_version(),
                live=False, followup=False,
                conversation_decision=ctx.decision)
        if decision["decision"] == "new":
            if decision.get("kind") == "reset" and not \
                    (decision.get("question") or "").strip():
                if ctx.session_id and cfg.ai_flag(
                        "conversation_memory", True):
                    # marker turn: supersedes any pending intent and
                    # the answered anchor for later turns
                    self.store.add_turn(
                        ctx.session_id, ctx.raw_question, None,
                        "Context cleared.",
                        state={"context_cleared": True,
                               "raw_question": ctx.raw_question,
                               "decision": ctx.decision})
                return self._finish(
                    ctx.raw_question, Intent.CLARIFY, None,
                    "Context cleared. Ask a new question about your "
                    "database.", [], [], None, [], ctx.started,
                    scope="in_scope", outcome="answered",
                    session_id=ctx.session_id,
                    catalog_version=self.store.catalog_version(),
                    live=False, followup=False,
                    conversation_decision=ctx.decision)
            ctx.question = decision.get("question") or ctx.question
            ctx.followup = False
            return None
        # follow-up: inherit from the anchor turn only
        ctx.followup = True
        kind = decision.get("kind", "")
        question = decision.get("question") or ctx.question
        if kind == "explain":
            return self._finish(
                ctx.raw_question, Intent.EXPLAIN, None,
                planner.explain_answer(anchor), [], [], None, [],
                ctx.started, scope="in_scope", outcome="answered",
                session_id=ctx.session_id,
                catalog_version=self.store.catalog_version(),
                live=False, followup=True,
                conversation_decision=ctx.decision)
        transform = planner.transform_followup(
            question, [anchor], catalog=ctx.catalog,
            tenant_id=self.tenant_id,
            dialect=getattr(self.adapter, "dialect", ""))
        if transform:
            ctx.question = transform["question"]
            ctx.followup_sql = transform["sql"]
            ctx.followup_chart = transform.get("chart", "")
            ctx.followup_explanation = transform.get("explanation", "")
            ctx.followup_slots = transform.get("slots", {})
        else:
            ctx.question, _ = planner.resolve_followup(
                question, [anchor], catalog=ctx.catalog,
                tenant_id=self.tenant_id)
            ctx.followup_slots = planner.expected_slots(
                ctx.question, ctx.catalog, anchor, self.tenant_id)
        return None

    def _prepare_understand_scope(self, ctx: _AskContext) -> dict | None:
        cfg = self.config
        if ctx.llm_only:
            # Ablation: understanding + scope guard are OFF.  The LLM
            # receives schema + question and must clarify itself for
            # unrelated/mutation asks; guardrails still block writes.
            ctx.understanding = None
            ctx.catalog_version = self.store.catalog_version()
            ctx.scope = {"scope": "in_scope", "score": 1.0,
                         "reason": "llm_only ablation (scope bypassed)"}
            return None
        # A trailing chart suffix ("give as line chart") is presentation
        # only; left in, "line" can be misread as a measure column.
        understand_q = re.sub(r"\.?\s*give as (\w+ )?chart$", "",
                              ctx.question, flags=re.I)
        # segment markers are bookkeeping, not question content; for a
        # planner transform the segment semantics are carried in the
        # expected slots, so parse only the base question
        if ctx.followup_sql:
            understand_q = understand_q.split(" — follow-up:")[0]
        else:
            understand_q = understand_q.replace(" — follow-up: ", "; ")
        ctx.understanding = understanding_svc.understand(
            understand_q, ctx.catalog, ctx.glossary,
            self.store.load_metrics(), tenant_id=self.tenant_id)
        ctx.catalog_version = self.store.catalog_version()
        # SCOPE GUARD: before cache, LLM or any DB query. Greetings and
        # out-of-scope questions (weather, news, general knowledge, unrelated
        # coding) get a polite redirect and never touch the database.
        if cfg.scope_flag("enabled", True) and not ctx.followup:
            ctx.scope = scope_svc.classify(
                ctx.question, ctx.catalog, ctx.glossary, self.store.load_metrics(),
                tenant_id=self.tenant_id,
                threshold=float(cfg.scope_flag("relevance_threshold", 0.2)))
            if ctx.scope["scope"] != "in_scope":
                outcome = {"greeting": "greeting", "out_of_scope": "out_of_scope",
                           "ambiguous": "ambiguous"}[ctx.scope["scope"]]
                if ctx.scope["scope"] == "ambiguous":
                    self._remember_pending(ctx, ctx.question,
                                           "scope_ambiguous")
                return self._finish(
                    ctx.question, Intent.CLARIFY, None, ctx.scope["answer"], [], [],
                    None, [], ctx.started, scope=ctx.scope["scope"], outcome=outcome,
                    scope_score=ctx.scope["score"], scope_reason=ctx.scope["reason"],
                    session_id=ctx.session_id, catalog_version=ctx.catalog_version,
                    live=False, cached=False)
        return None

    def _stage_prepare(self, ctx: _AskContext) -> dict | None:
        """Normalise, resolve follow-ups, sensitive/catalog/scope guards."""
        for step in (self._prepare_normalise_sensitive,
                     self._prepare_load_catalog,
                     self._prepare_conversation,
                     self._prepare_understand_scope):
            early = step(ctx)
            if early is not None:
                return early
        return None

    def _stage_cache(self, ctx: _AskContext) -> dict | None:
        cfg = self.config
        ctx.cache_key = router.cache_key(ctx.question,
                                         getattr(self.adapter, "name", ""),
                                         ctx.role, ctx.catalog_version)
        ctx.cache_key = f"{self.tenant_id}:{ctx.cache_key}"
        if ctx.llm_only:
            ctx.cache_key = "llm_only:" + ctx.cache_key
        ttl = int(cfg.ai_flag("cache_ttl_seconds", 3600))
        if cfg.ai_flag("semantic_cache", True) and ttl > 0 \
                and not ctx.followup and not ctx.llm_only:
            cached = self.dist_cache.get(ctx.cache_key) or \
                self.store.cache_get(ctx.cache_key, ttl)
            if cached:
                out = {**cached, "cached": True, "live": False,
                       "catalog_version": ctx.catalog_version,
                       "latency_ms": round((time.time() - ctx.started) * 1000)}
                self._log(ctx.question, out, ctx.started, ctx.session_id,
                          ctx.catalog_version, outcome="cached")
                if ctx.session_id and cfg.ai_flag(
                        "conversation_memory", True):
                    # a cached answer is still a conversation turn:
                    # without this, the next follow-up has no context
                    self.store.add_turn(
                        ctx.session_id, ctx.question, out.get("sql"),
                        out.get("answer", ""),
                        state={"raw_question": ctx.raw_question,
                               "columns": out.get("columns", []),
                               "rows": (out.get("rows") or [])[:20],
                               "chart": out.get("chart"),
                               "followups": out.get("followups", []),
                               "decision": ctx.decision,
                               "slots": ctx.followup_slots})
                return out
        return None

    def _stage_metadata(self, ctx: _AskContext) -> dict | None:
        if ctx.llm_only:
            ctx.intent = Intent.ANSWER  # LLM declares its own intent
            return None
        ctx.intent = route_intent(ctx.question, self.tenant_id)
        if ctx.intent is Intent.METADATA:
            assert ctx.catalog is not None
            answer = _metadata_answer(ctx.question, ctx.catalog)
            if ctx.session_id and self.config.ai_flag(
                    "conversation_memory", True):
                # marker turn supersedes pending intent; the answered
                # anchor remains available for a later follow-up
                self.store.add_turn(
                    ctx.session_id, ctx.question, None, answer,
                    state={"metadata": True,
                           "raw_question": ctx.raw_question,
                           "decision": ctx.decision})
            return self._finish(ctx.question, ctx.intent, None, answer, [], [], None,
                                [], ctx.started, scope="in_scope", outcome="answered",
                                conversation_decision=ctx.decision,
                                session_id=ctx.session_id,
                                catalog_version=ctx.catalog_version, live=False)
        return None

    def _stage_retrieve(self, ctx: _AskContext) -> dict | None:
        cfg = self.config
        if ctx.llm_only:
            # Ablation: whole catalog schema, nothing else -- no
            # schema-linking rules, glossary, grounded values, entity
            # linking, metrics, planner, few-shot examples or
            # similar-question reuse.
            ctx.tables = list(ctx.catalog.tables)
            ctx.glossary = []
            ctx.grounded, ctx.entities = [], []
            ctx.matched_metrics, ctx.plan, ctx.examples = [], None, []
            return None
        ctx.tables = retrieval.link_schema(ctx.question, ctx.catalog, ctx.glossary,
                                           self.config.top_k_tables,
                                           embedder=self.embedder)
        from ocientai.adapters.mock_llm import MockLlmProvider
        if isinstance(self.llm, MockLlmProvider):
            # The mock is a local rule engine, not a token-billed model:
            # its catalog-derived composers need the whole catalog
            # (schema linking alone omits join partners a shape needs,
            # e.g. the fact table behind 'monthly revenue').  Linked
            # tables stay first so prompt truncation drops the rest.
            linked = {t.name for t in ctx.tables}
            ctx.tables = ctx.tables + [t for t in ctx.catalog.tables
                                       if t.name not in linked]
        ctx.grounded = retrieval.ground_values(ctx.question, ctx.tables)
        if cfg.ai_flag("entity_linking", True):
            ctx.entities = entity_link.link_entities(ctx.question, ctx.tables,
                                                     ctx.glossary)
            known = {(g["table"], g["column"], g["value"]) for g in ctx.grounded}
            ctx.grounded += [e for e in ctx.entities if e["table"]
                             and (e["table"], e["column"], e["value"]) not in known]
        ctx.matched_metrics = metric_svc.match_metrics(
            ctx.question, self.store.load_metrics()) \
            if cfg.ai_flag("metrics", True) else []
        ctx.plan = planner.plan_question(ctx.question, ctx.tables,
                                         ctx.matched_metrics) \
            if cfg.ai_flag("planner", True) else None
        budget = tokens.TokenBudget(cfg)
        examples_budget = int(budget.usable_input
                              * budget.budgets.get("examples", 0.20))
        ctx.examples = retrieval.retrieve_examples(
            ctx.question, self.store.examples(),
            self.config.top_k_examples, embedder=self.embedder,
            max_per_table=3, token_budget=examples_budget)
        if cfg.scope_flag("log_questions", True):
            seen = {e["question"].lower() for e in ctx.examples}
            for past in self.store.similar_questions(
                    ctx.question, int(cfg.scope_flag("similar_questions", 3))):
                if past["question"].lower() not in seen:
                    ctx.examples.append({"question": past["question"],
                                         "sql": past["sql"],
                                         "source": "question_log", "table": ""})
        return None

    def _stage_prompt(self, ctx: _AskContext) -> dict | None:
        cfg = self.config
        if ctx.llm_only:
            history_text = ""
            if ctx.history:
                turns = []
                for turn in reversed(ctx.history[:5]):
                    turns.append(
                        f"PREVIOUS Q: {turn.get('question', '')}\n"
                        f"PREVIOUS SQL: {turn.get('sql') or '(none)'}")
                history_text = "\n\n".join(turns) + "\n\n"
            ctx.prompt = (
                "SCHEMA:\n" + retrieval.schema_prompt(
                    ctx.tables, ctx.catalog, [])
                + f"\n\nDIALECT: "
                  f"{getattr(self.adapter, 'dialect', 'ansi')}\n\n"
                + history_text
                + f"QUESTION: {ctx.question}")
            ctx.token_usage = {"total": len(ctx.prompt) // 4}
            return None
        examples_text = "\n\n".join(
            f"EXAMPLE Q: {e['question']}\nEXAMPLE SQL: {e['sql']}"
            for e in ctx.examples)
        sections = {
            "schema": "SCHEMA:\n" + retrieval.schema_prompt(
                ctx.tables, ctx.catalog, ctx.glossary),
            "glossary": ("GROUNDED VALUES: " + "; ".join(
                f"{g['table']}.{g['column']} = '{g['value']}'"
                for g in ctx.grounded)) if ctx.grounded else "",
            "metrics": metric_svc.metric_prompt(ctx.matched_metrics),
            "examples": future.wrap_untrusted("examples", examples_text)
                if cfg.future_flag("injection_defence", True) else examples_text,
            "history": ((planner.plan_prompt(ctx.plan) + "\n")
                        if ctx.plan else "")
                       + planner.conversation_prompt(
                           ctx.decision, ctx.history,
                           ctx.followup_slots),
            "question": ("UNDERSTANDING (parsed, catalog-grounded; correct "
                         "it in your reply if wrong): "
                         + __import__("json").dumps(
                             ctx.understanding.to_dict()
                             if ctx.understanding else {}) + "\n"
                         f"INTENT: {ctx.intent.value}\n"
                        f"DIALECT: {getattr(self.adapter, 'dialect', 'ansi')}\n"
                        f"QUESTION: {ctx.question}"),
        }
        ctx.prompt, ctx.token_usage = tokens.TokenBudget(cfg).assemble(sections)
        return None

    def _generate_clarify_ambiguous(self, ctx: _AskContext) -> dict | None:
        if ctx.understanding is not None and \
                ctx.understanding.operation == "clarify_ambiguous":
            answer = (ctx.understanding.ambiguities or
                      ["Could you be more specific?"])[0]
            self._remember_pending(ctx, ctx.question,
                                   "clarify_ambiguous")
            return self._finish(
                ctx.question, Intent.CLARIFY, None, answer, [], [], None,
                [], ctx.started, scope="ambiguous", outcome="clarify",
                session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False,
                understanding=ctx.understanding.to_dict())
        return None

    def _mock_composed_result(self, ctx: _AskContext):
        result = None
        from ocientai.adapters.mock_llm import MockLlmProvider
        if isinstance(self.llm, MockLlmProvider) \
                and ctx.understanding is not None:
            _per = re.search(r"\baverage\b.*\bper (\w+)\b.*\bby \w+",
                             ctx.question, re.IGNORECASE)
            _entities = {t.name.lower() for t in ctx.catalog.tables} | {
                t.name.lower().rstrip("s") for t in ctx.catalog.tables}
            if _per and _per.group(1).lower().rstrip("s") in _entities:
                # Nested aggregate (average X per entity by dimension):
                # flat AVG composition is wrong here; the mock's
                # catalog-derived nested-average composer owns it.
                return None
            composed = understanding_svc.compose_sql(
                ctx.understanding, ctx.catalog,
                getattr(self.adapter, "dialect", "sqlite"))
            if composed:
                sql, chart, explanation = composed
                from ocientai.domain.models import ChartSpec
                result = SqlResult(
                    intent=Intent(ctx.understanding.intent)
                    if ctx.understanding.intent in
                    ("answer", "chart", "table", "sql_only") else Intent.ANSWER,
                    sql=guardrails.validate_sql(sql),
                    explanation=explanation,
                    assumptions=["composed from parsed understanding "
                                 "(mock/demo mode)"],
                    chart=ChartSpec(chart[0], chart[1], chart[2],
                                    explanation) if chart else None,
                    confidence=max(ctx.understanding.confidence, 0.85))
        return result

    def _generate_result(self, ctx: _AskContext):
        """Mock-compose / LLM generate / offline template, or failure."""
        cfg = self.config
        if ctx.followup_sql:
            from ocientai.domain.models import ChartSpec
            return SqlResult(
                intent=Intent.CHART if ctx.followup_chart
                else Intent.ANSWER,
                sql=guardrails.validate_sql(__import__(
                    "ocientai.services.dialect", fromlist=["x"]
                ).normalise_sql(ctx.followup_sql,
                                getattr(self.adapter, "dialect", ""))),
                explanation=ctx.followup_explanation
                or "Follow-up transform of the previous query.",
                assumptions=["transformed from previous turn's SQL"],
                chart=ChartSpec(ctx.followup_chart, "", "",
                                ctx.followup_explanation)
                if ctx.followup_chart else None,
                confidence=0.9), None
        result, error = (None, None) if ctx.llm_only else \
            (self._mock_composed_result(ctx), None)
        if result is None:
            result, error = self._generate_with_correction(
                ctx.prompt, ctx)
        if result is None and not ctx.llm_only \
                and cfg.future_flag("offline_mode", True):
            template = future.offline_template_sql(ctx.question, ctx.catalog)
            if template:
                result = SqlResult(intent=Intent(template["intent"]),
                                   sql=template["sql"],
                                   explanation="Offline template answer "
                                               "(LLM unreachable).",
                                   confidence=0.6)
                ctx.degraded = "llm_unreachable_template"
        if result is not None and result.sql:
            from ocientai.services.dialect import normalise_sql
            from dataclasses import replace as _replace_sql
            result = _replace_sql(result, sql=normalise_sql(
                result.sql, getattr(self.adapter, "dialect", "")))
        if result is None:
            self._remember_pending(ctx, ctx.question,
                                   "generation_error")
            return None, self._finish(
                ctx.question, Intent.CLARIFY, None,
                f"I could not generate a valid query ({error}). "
                "Try rephrasing or naming the table.", [], [], None,
                [], ctx.started, scope="in_scope", outcome="error",
                session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False)
        return result, None

    def _validate_result_understanding(self, ctx: _AskContext, result):
        if getattr(result, "understanding", None):
            checked = understanding_svc.validate_understanding(
                result.understanding, ctx.catalog, sql=result.sql or "")
            if checked["dropped"]:
                log.warning("LLM understanding dropped unknown refs: %s",
                            checked["dropped"])
            from dataclasses import replace as _replace
            result = _replace(result, understanding=checked["understanding"])
            if checked["understanding"] and ctx.understanding is not None:
                ctx.understanding = ctx.understanding  # parsed kept for audit
            if ctx.llm_only:
                # Slot validation stays ON in ablation, against the
                # slots the LLM itself declared (catalog-checked).
                # Unknown tables/columns it declared are a slot
                # failure, not silently dropped.
                ctx.llm_understanding_dropped = list(checked["dropped"])
                declared = checked["understanding"]
                if declared:
                    ctx.understanding = understanding_svc.Understanding(
                        question=ctx.question,
                        intent=declared.get("intent", "answer"),
                        operation=declared.get("operation", ""),
                        entity_table=declared.get("entity_table", ""),
                        measure_table=declared.get("measure_table", ""),
                        measure_column=declared.get("measure_column", ""),
                        dimension_table=declared.get(
                            "dimension_table", ""),
                        dimension_column=declared.get(
                            "dimension_column", ""),
                        filters=declared.get("filters", []),
                        time_range=declared.get("time_range", {}),
                        granularity=declared.get("granularity", ""),
                        sort=declared.get("sort", ""),
                        limit=declared.get("limit"),
                        detail=dict(declared.get("detail") or {}),
                        scope="in_scope", confidence=result.confidence)
                    # declared sort is advisory unless question ranks
                    if not re.search(r"\b(top|bottom|highest|lowest|best|worst|rank|sorted|sort|order by|peak|busiest|most|least)\b", ctx.question, re.I) and not declared.get("limit"):
                        ctx.understanding.detail["sort_advisory"] = True
                    # follow-up inheritance (validation): short turn
                    # inherits prior grouping/filters unless replaced
                    if ctx.history and len(ctx.question.split()) <= 6:
                        prior = next(((t.get("state") or {}).get("understanding") or {}
                                      for t in ctx.history if t.get("sql")), {})
                        if prior:
                            if not ctx.understanding.dimension_column and prior.get("dimension_column"):
                                ctx.understanding.dimension_column = prior["dimension_column"]
                                ctx.understanding.dimension_table = prior.get("dimension_table", "")
                            known = {f.get("column") for f in ctx.understanding.filters}
                            for f in prior.get("filters") or []:
                                if f.get("column") not in known:
                                    ctx.understanding.filters.append(f)
        return result

    def _verify_generated(self, ctx: _AskContext, result):
        cfg = self.config
        result, ctx.verdict = self._critic_round(
            result, ctx.question, ctx.catalog, ctx.matched_metrics,
            ctx.prompt, ctx=ctx,
            # a planner transform edits one slot of an already-gated
            # query: verify the transform slots, don't re-litigate the
            # base measure/table the previous turn established
            understanding=None if ctx.followup_sql else ctx.understanding,
            expected=ctx.followup_slots)
        if cfg.future_flag("ast_verification", True) and result.sql:
            ast = future.verify_ast(result.sql, ctx.catalog, ctx.matched_metrics)
            ctx.verdict = {"ok": ctx.verdict["ok"] and ast["ok"],
                           "issues": ctx.verdict["issues"] + ast["issues"],
                           "warnings": ctx.verdict["warnings"] + ast["warnings"],
                           "ast": ast}
        policies = cfg.improvement_flag("row_column_policies", {}) or {}
        if policies:
            secured = improvements.apply_row_column_security(columns, rows, ctx.role, policies)
            columns, rows = secured["columns"], secured["rows"]
            if secured["denied_columns"] or secured["rows_filtered"]:
                warnings.append(f"Row/column security applied for '{ctx.role}'.")
            ctx.security = secured
        ctx.calibrated = future.calibrated_confidence(
            result.confidence, critic_ok=ctx.verdict["ok"],
            critic_issues=len(ctx.verdict["issues"]),
            scope_score=ctx.scope.get("score", 1.0), grounded=len(ctx.grounded))
        return result

    def _generate_abstain(self, ctx: _AskContext, result) -> dict | None:
        cfg = self.config
        if ctx.llm_only:
            return None
        if cfg.future_flag("calibrated_confidence", True) and future.should_abstain(
                ctx.calibrated["score"],
                float(cfg.future_flag("abstain_threshold", 0.35))) \
                and result.intent is not Intent.SQL_ONLY:
            self._remember_pending(ctx, ctx.question, "abstained")
            return self._finish(
                ctx.question, Intent.CLARIFY, result.sql,
                "I'm not confident enough in that query to run it "
                f"(calibrated confidence {ctx.calibrated['score']:.2f}). "
                "Please clarify the table, metric or time range.",
                [], [], None, ctx.verdict["warnings"], ctx.started, scope="in_scope",
                outcome="abstained", session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False,
                confidence=result.confidence,
                calibrated_confidence=ctx.calibrated,
                provenance=future.provenance(
                    result.sql, ctx.catalog, model=cfg.llm.model,
                    provider=cfg.llm.provider,
                    catalog_version=ctx.catalog_version,
                    adapter=getattr(self.adapter, "name", "")))
        return None

    def _generate_clarify_result(self, ctx: _AskContext, result) -> dict | None:
        cfg = self.config
        if not result.sql and (result.intent in (Intent.METADATA, Intent.EXPLAIN)
                               or re.search(r"\b(columns?|schema|describe|fields?|tables?)\b", ctx.question, re.I)):
            return self._finish(
                ctx.question, Intent.METADATA, None,
                _metadata_answer(ctx.question, ctx.catalog), [], [], None,
                [], ctx.started, scope="in_scope", outcome="answered",
                session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False,
                confidence=result.confidence)
        if result.intent is Intent.CLARIFY or not result.sql:
            self._remember_pending(ctx, ctx.question, "clarify_result")
            return self._finish(
                ctx.question, Intent.CLARIFY, None,
                result.explanation or "Could you clarify that question?",
                [], [], None, ctx.verdict["warnings"], ctx.started,
                scope="in_scope", outcome="clarify",
                session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False,
                confidence=result.confidence,
                calibrated_confidence=ctx.calibrated,
                provider=cfg.llm.provider,
                mock_mode=cfg.llm.provider == "mock")
        return None

    def _slot_gate(self, ctx: _AskContext, result) -> dict | None:
        """Confident-wrong guard: every understood slot (group, filter,
        join/table, measure, limit, sort, granularity, time) must be
        present in the SQL, else clarify and run nothing."""
        if not result.sql or result.intent is Intent.CLARIFY:
            return None
        if ctx.llm_only and ctx.llm_understanding_dropped:
            gate = {"ok": False,
                    "issues": ["LLM declared unknown catalog refs: "
                               + ", ".join(
                                   ctx.llm_understanding_dropped)],
                    "missing": ["catalog_refs"]}
        else:
            gate = critic.validate_slots(
                result.sql,
                None if ctx.followup_sql else ctx.understanding,
                ctx.catalog, ctx.followup_slots)
        if gate["ok"] and ctx.llm_only and ctx.history and result.sql and \
                re.match(r"\s*select\s+\*\s+from\s+\w+\s*(where|order|limit|;|$)", result.sql, re.I):
            prior_sql = next((t.get("sql") or "" for t in ctx.history if t.get("sql")), "")
            if re.search(r"\b(group by|order by)\b", prior_sql, re.I) and len(ctx.question.split()) <= 6:
                gate = {"ok": False, "issues": ["follow-up SELECT * drops prior grouping/ranking"],
                        "missing": ["group"]}
        if gate["ok"]:
            return None
        log.warning("slot gate blocked SQL: %s", gate["issues"])
        self._remember_pending(ctx, ctx.question, "slot_gate")
        return self._finish(
            ctx.question, Intent.CLARIFY, None,
            "I couldn't verify that query covers everything you asked ("
            + "; ".join(gate["issues"])
            + "), so I didn't run it. Could you clarify the table, "
              "metric, grouping or filter?",
            [], [], None, ctx.verdict.get("warnings", []), ctx.started,
            scope="ambiguous", outcome="slot_validation_clarify",
            session_id=ctx.session_id,
            catalog_version=ctx.catalog_version, live=False,
            confidence=result.confidence, slot_issues=gate["issues"],
            missing_slots=gate["missing"],
            understanding=(ctx.understanding.to_dict()
                           if ctx.understanding else None))

    def _finalize_generated(self, ctx: _AskContext, result) -> dict | None:
        cfg = self.config
        if not ctx.llm_only:
            result = self._maybe_escalate(ctx, result)
        if ctx.intent is not Intent.ANSWER and not ctx.llm_only:
            result = self._with_intent(result, ctx.intent)
        early = self._slot_gate(ctx, result)
        if early is not None:
            return early
        ctx.result = result
        # Metric-reuse notes are internal diagnostics (kept in critic
        # verdict), not user-facing warnings.
        ctx.warnings = guardrails.ocient_warnings(result.sql or "", ctx.catalog) \
            + [w for w in ctx.verdict["warnings"]
               if "canonical definition" not in w and "should reuse" not in w
               and "aggregating in a CTE" not in w]
        if cfg.future_flag("fairness_check", True):
            ctx.warnings += future.fairness_warnings(result.sql or "", ctx.question)
        access = audit.column_access_check(result.sql or "", ctx.role, cfg)
        if not access["ok"] and result.intent is not Intent.SQL_ONLY:
            return self._finish(
                ctx.question, Intent.CLARIFY, result.sql,
                "Blocked by column access policy for role '" + ctx.role + "': "
                + ", ".join(access["blocked"]),
                [], [], None, ctx.warnings, ctx.started, scope="in_scope",
                outcome="blocked_column_access", session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False,
                confidence=result.confidence)
        return None

    def _stage_generate(self, ctx: _AskContext) -> dict | None:
        """Generate + critic/AST/calibration/abstain/escalate/access checks."""
        early = self._generate_clarify_ambiguous(ctx)
        if early is not None:
            return early
        result, early = self._generate_result(ctx)
        if early is not None:
            return early
        result = self._validate_result_understanding(ctx, result)
        result = self._verify_generated(ctx, result)
        early = self._generate_abstain(ctx, result)
        if early is not None:
            return early
        early = self._generate_clarify_result(ctx, result)
        if early is not None:
            return early
        return self._finalize_generated(ctx, result)

    def _maybe_escalate(self, ctx: _AskContext, result: SqlResult) -> SqlResult:
        if self.escalation_llm is not None and router.should_escalate(
                result.confidence, ctx.verdict["ok"], self.config):
            bigger = None
            try:
                bigger = self.escalation_llm.generate_sql(system_prompt(self.tenant_id), ctx.prompt)
                bigger = self._with_sql(bigger, guardrails.validate_sql(bigger.sql))
                if bigger.confidence >= result.confidence:
                    result, ctx.escalated = bigger, True
                    ctx.verdict = critic.verify_sql(
                        result.sql, ctx.question, ctx.catalog,
                        ctx.matched_metrics,
                        understanding=ctx.understanding,
                        expected=ctx.followup_slots)
            except Exception as exc:
                log.warning("escalation failed: %s", exc)
        return result

    def _stage_execute(self, ctx: _AskContext) -> dict | None:
        """Huge-table / cost guards, then read-only execution."""
        cfg = self.config
        result = ctx.result
        assert result is not None
        if not (result.sql and result.intent is not Intent.SQL_ONLY):
            return None
        for guard_fn, outcome in ((guardrails.huge_table_guard, "blocked_guard"),
                                  (guardrails.explain_gate, "blocked_cost")):
            if guard_fn is guardrails.huge_table_guard:
                gate = guard_fn(result.sql, ctx.catalog, cfg)
            else:
                gate = guard_fn(self.adapter, result.sql, cfg)
            ctx.warnings += gate["warnings"]
            if not gate["ok"]:
                return self._finish(
                    ctx.question, Intent.CLARIFY, result.sql,
                    "I didn't run that query: " + " ".join(gate["issues"]),
                    [], [], None, ctx.warnings, ctx.started, scope="in_scope",
                    outcome=outcome, session_id=ctx.session_id,
                    catalog_version=ctx.catalog_version, live=False,
                    explanation=result.explanation, confidence=result.confidence)
        sql = guardrails.apply_limit(result.sql, self.config.row_limit,
                                     getattr(self.adapter, 'dialect', 'ansi'))
        ctx.live = True  # executed against the live DB at ask time
        try:
            from ocientai.services.result_budget import execute_bounded
            ctx.columns, ctx.rows = execute_bounded(
                self.adapter, sql, self.config.row_limit,
                self.config.query_timeout_seconds,
                byte_limit=int(self.config.perf_flag(
                    "result_byte_limit", 8 * 1024 * 1024)))
        except Exception as exc:  # one execution-feedback correction round
          try:
            if ctx.llm_only:
                raise RuntimeError(
                    "llm_only ablation: no execution correction") from exc
            corrected = self.llm.generate_sql(
                system_prompt(self.tenant_id),
                ctx.prompt + f"\nEXECUTION ERROR: {exc}\nReturn corrected JSON only.")
            sql = guardrails.apply_limit(guardrails.validate_sql(corrected.sql),
                                         self.config.row_limit,
                                         getattr(self.adapter, 'dialect', 'ansi'))
            early = self._slot_gate(ctx, corrected)
            if early is not None:
                return early
            from ocientai.services.result_budget import execute_bounded
            ctx.columns, ctx.rows = execute_bounded(
                self.adapter, sql, self.config.row_limit,
                self.config.query_timeout_seconds,
                byte_limit=int(self.config.perf_flag(
                    "result_byte_limit", 8 * 1024 * 1024)))
            ctx.result = corrected
          except Exception as exc2:
            log.warning("execution correction failed: %s", exc2)
            self._remember_pending(ctx, ctx.question,
                                   "execution_error")
            return self._finish(
                ctx.question, Intent.CLARIFY, result.sql,
                "I couldn't run that query against the database "
                f"({type(exc2).__name__}). Try a narrower question "
                "or a smaller time range.",
                [], [], None, ctx.warnings, ctx.started,
                scope="in_scope", outcome="execution_error",
                session_id=ctx.session_id,
                catalog_version=ctx.catalog_version, live=False,
                explanation=result.explanation,
                confidence=result.confidence)
        return None

    def _present_rows(self, ctx: _AskContext, result):
        """Answer text, masking, calibration, chart/DP/forecast/narration."""
        cfg = self.config
        columns, warnings = ctx.columns, ctx.warnings
        answer = self._answer(result, columns, ctx.rows)
        rows = [list(r) for r in ctx.rows]
        masked: list[str] = []
        if cfg.ai_flag("privacy_masking", True):
            rows, masked = critic.mask_rows(columns, rows, ctx.role, ctx.catalog)
            if masked:  # only restricted roles ever reach here
                warnings.append(
                    f"Privacy: {', '.join(masked)} hidden for the "
                    f"'{ctx.role}' role.")
        policies = cfg.improvement_flag("row_column_policies", {}) or {}
        if policies:
            secured = improvements.apply_row_column_security(columns, rows, ctx.role, policies)
            columns, rows = secured["columns"], secured["rows"]
            if secured["denied_columns"] or secured["rows_filtered"]:
                warnings.append(f"Row/column security applied for '{ctx.role}'.")
            ctx.security = secured
        ctx.calibrated = future.calibrated_confidence(
            result.confidence, critic_ok=ctx.verdict["ok"],
            critic_issues=len(ctx.verdict["issues"]),
            scope_score=ctx.scope.get("score", 1.0),
            executed=ctx.live, rows=len(rows), grounded=len(ctx.grounded))
        chart = self._chart_for(ctx, result, columns, rows)
        if cfg.future_flag("differential_privacy", False):
            rows, dp_notes = future.apply_dp(
                columns, rows, float(cfg.future_flag("dp_epsilon", 1.0)),
                int(cfg.future_flag("dp_min_cell", 5)))
            warnings += dp_notes
        forecast = self._forecast_for(columns, rows)
        narration, output_check = self._narration_for(ctx, result, answer,
                                                      columns, rows)
        return (answer, columns, rows, masked, warnings, chart, forecast,
                narration, output_check)

    def _present_queue_active(self, ctx: _AskContext, result, threshold):
        cfg = self.config
        queued = None
        if ctx.llm_only:
            return None  # ablation answers never enter training queues
        if cfg.ai_flag("active_learning", True) and result.confidence < threshold:
            queued = self.store.queue_active_learning(
                ctx.question, result.sql, result.confidence,
                "low confidence" + ("" if ctx.verdict["ok"] else "; critic: "
                                    + "; ".join(ctx.verdict["issues"])))
        return queued

    def _present_finish(self, ctx: _AskContext, result, answer, columns,
                        rows, chart, warnings, narration, output_check,
                        forecast, queued, masked):
        cfg = self.config
        return self._finish(
            ctx.question, result.intent, result.sql, answer, columns, rows, chart,
            warnings, ctx.started, explanation=result.explanation,
            confidence=result.confidence, assumptions=result.assumptions,
            insights=narration["insights"], followups=narration["followups"],
            conversation_decision=ctx.decision,
            plan=ctx.plan, critic=ctx.verdict, entities=ctx.entities,
            metrics=[m["name"] for m in ctx.matched_metrics],
            language=ctx.language, followup=ctx.followup, escalated=ctx.escalated,
            understanding=(ctx.understanding.to_dict()
                           if ctx.understanding else None),
            active_learning_id=queued, masked_columns=masked,
            verified=(improvements.verified_match(ctx.question, self._cached_examples(),
                                                  self._cached_golden())
                      if cfg.improvement_flag("verified_badge", True)
                      and not ctx.llm_only else None),
            row_column_security=getattr(ctx, "security", {}),
            narrator_provenance=improvements.narrator_provenance(
                narration["insights"], columns, rows, result.sql or ""),
            chart_export={"formats": ["csv", "json", "svg"],
                          "svg": improvements.chart_export_svg(columns, rows, result.explanation or "")}
            if chart else None,
            intent_calibration=improvements.intent_calibration(self._cached_feedback()),
            token_usage=ctx.token_usage, scope='in_scope', outcome='answered',
            scope_score=ctx.scope.get('score'), session_id=ctx.session_id,
            catalog_version=ctx.catalog_version, live=ctx.live, cached=False,
            calibrated_confidence=ctx.calibrated, forecast=forecast,
            degraded=ctx.degraded, output_guardrail=output_check,
            provider=cfg.llm.provider, mock_mode=cfg.llm.provider == "mock",
            canary=future.canary_resolve(cfg, ctx.session_id),
            provenance=future.provenance(
                result.sql, ctx.catalog, model=cfg.llm.model,
                provider=cfg.llm.provider, catalog_version=ctx.catalog_version,
                row_count=len(rows), columns=columns,
                adapter=getattr(self.adapter, "name", ""))
            if cfg.future_flag("provenance", True) else None,
            cost=future.cost_accounting(
                latency_ms=round((time.time() - ctx.started) * 1000),
                tokens=ctx.token_usage.get("total", 0)
                if isinstance(ctx.token_usage, dict) else 0,
                rows=len(rows), model=cfg.llm.model,
                budget={"max_tokens": cfg.future_flag("budget_max_tokens", 0),
                        "max_co2_grams": cfg.future_flag("budget_max_co2_grams", 0),
                        "max_latency_ms": cfg.future_flag("budget_max_latency_ms", 0)})
            if cfg.future_flag("cost_accounting", True) else None)

    def _present_persist(self, ctx: _AskContext, result, answer, out,
                         threshold):
        cfg = self.config
        if ctx.session_id and cfg.ai_flag("conversation_memory", True):
            self.store.add_turn(
                ctx.session_id, ctx.question, result.sql, answer,
                state={"raw_question": ctx.raw_question,
                       "columns": out.get("columns", []),
                       "rows": (out.get("rows") or [])[:20],
                       "chart": out.get("chart"),
                       "followups": out.get("followups", []),
                       "decision": ctx.decision,
                       "slots": ctx.followup_slots,
                       "understanding": (ctx.understanding.to_dict()
                                         if ctx.understanding else {})})
        if cfg.ai_flag("semantic_cache", True) \
                and result.confidence >= threshold and not ctx.llm_only:
            self.store.cache_put(ctx.cache_key, ctx.question, out)
            self.dist_cache.set(ctx.cache_key, out,
                                ttl_seconds=int(cfg.ai_flag(
                                    "cache_ttl_seconds", 3600)))

    def _stage_present(self, ctx: _AskContext) -> dict:
        """Answer text, masking, chart/forecast/insights, finish + persist."""
        cfg = self.config
        result = ctx.result
        assert result is not None
        (answer, columns, rows, masked, warnings, chart, forecast,
         narration, output_check) = self._present_rows(ctx, result)
        threshold = float(cfg.ai_flag("confidence_threshold", 0.55))
        queued = self._present_queue_active(ctx, result, threshold)
        out = self._present_finish(ctx, result, answer, columns, rows,
                                   chart, warnings, narration,
                                   output_check, forecast, queued, masked)
        self._present_persist(ctx, result, answer, out, threshold)
        return out

    def _chart_for(self, ctx: _AskContext, result: SqlResult,
                   columns: list[str], rows: list[Any]) -> dict | None:
        chart = asdict(result.chart) if result.chart else None
        if self.config.ai_flag("chart_recommender", True):
            chart = insights.recommend_chart(columns, rows, result.intent.value,
                                             ctx.question, self.tenant_id) or chart
        chart = chart or self._auto_chart(result, columns, rows)
        requested = next((t for t in improvements.CHART_TYPES
                          if t in ctx.question.lower()), "")
        if requested and columns and rows:
            # donut is a pie variant in the follow-up vocabulary
            chart = improvements.chart_spec(
                columns, rows, "pie" if requested == "donut" else requested) or chart
        if chart and chart.get("chart_type") == "bar" and columns and any(
                w in columns[0].lower()
                for w in ("date", "ts", "time", "month", "day", "year")):
            chart["chart_type"] = "line"
        return chart

    def _forecast_for(self, columns: list[str], rows: list[Any]) -> dict:
        cfg = self.config
        if cfg.future_flag("forecast", True) and len(columns) >= 2 and len(rows) >= 4:
            labels = [r[0] for r in rows]
            values = [r[1] for r in rows if isinstance(r[1], (int, float))]
            if len(values) == len(rows):
                out = {"anomalies": future.anomaly_explanation(labels,
                                                                values)}
                # Forecast/period comparison only for time series;
                # a categorical pie (cities by count) has no next period.
                if insights.is_temporal_series(columns, rows,
                                               self.tenant_id):
                    out["forecast"] = future.forecast_series(labels, values)
                    out["period_comparison"] = future.period_comparison(
                        values)
                return out
        return {}

    def _narration_for(self, ctx: _AskContext, result: SqlResult, answer: str,
                       columns: list[str],
                       rows: list[Any]) -> tuple[dict, dict]:
        narration = insights.narrate(columns, rows, result.intent.value,
                                     self.tenant_id) \
            if self.config.ai_flag("insights", True) \
            else {"insights": [], "followups": []}
        # Only auto-insights are checked/stripped; the answer itself is
        # built from the rows. Failures are internal (logged, recorded in
        # output_guardrail) — users just see fewer insights, no alarm.
        # chips regenerate from the new state: never re-offer the
        # chip just applied or one already encoded in the SQL
        _sql = (result.sql or "").lower()
        _raw = (getattr(ctx, "raw_question", "") or "").lower().strip(" ?.!,")
        def _applied(chip):
            c = chip.lower().strip(" ?.!,")
            if c == _raw:
                return True
            m = re.fullmatch(r"only (.+)", c)
            if m and f"= '{m.group(1)}'" in _sql:
                return True
            m = re.match(r"exclude (.+?) and show again", c)
            if m and f"!= '{m.group(1)}'" in _sql:
                return True
            m = re.match(r"top (\d+)\b", c)
            if m and re.search(rf"\blimit {m.group(1)}\b", _sql):
                return True
            return False
        narration = {**narration, "followups": [
            c for c in narration.get("followups", []) if not _applied(c)]}
        output_check = audit.verify_narration_numbers(narration["insights"], rows)
        if not output_check["ok"]:
            log.info("output guardrail hid unverifiable insights: %s",
                     output_check["invented_numbers"])
            narration = {"insights": [], "followups": narration["followups"]}
        return narration, output_check

    def _cached_examples(self):
        now = time.time()
        if now - getattr(self, "_examples_at", 0) > 60:
            self._examples_cache, self._examples_at = self.store.examples(), now
        return self._examples_cache
    def _cached_golden(self):
        now = time.time()
        if now - getattr(self, "_golden_at", 0) > 60:
            self._golden_cache, self._golden_at = self.store.golden_questions(), now
        return self._golden_cache
    def _cached_feedback(self):
        now = time.time()
        if now - getattr(self, "_feedback_at", 0) > 60:
            self._feedback_cache, self._feedback_at = self.store.feedback_rows(), now
        return self._feedback_cache

    # --- helpers ---
    @staticmethod
    def _prompt(question: str, intent: Intent, tables: list[Any],
                catalog: Catalog, glossary: list[Any],
                grounded: list[dict[str, Any]], examples: list[dict[str, Any]],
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

    def _generate_with_correction(
            self, prompt: str, ctx: _AskContext | None = None
    ) -> tuple[SqlResult | None, str | None]:
        """Generate SQL, feeding validation errors back for self-correction.
        Ablation mode is single-shot: no rule-feedback retries, so the
        measured SQL is the LLM's first structured answer."""
        result, error = None, None
        retries = 0 if (ctx is not None and ctx.llm_only) \
            else self.config.self_correction_retries
        system = (self._system_prompt(ctx) if ctx is not None
                  else system_prompt(self.tenant_id))
        for _attempt in range(retries + 1):
            try:
                result = self.llm.generate_sql(system, prompt)
                if result.sql:
                    result = self._with_sql(result, guardrails.validate_sql(result.sql))
                break
            except Exception as exc:
                log.warning("generation attempt failed: %s", exc)
                error = str(exc)
                prompt += f"\nPREVIOUS ATTEMPT FAILED: {error}\nReturn corrected JSON only."
                result = None
        return result, error

    def _critic_round(self, result: SqlResult, question: str, catalog: Catalog,
                      matched_metrics: list[dict[str, Any]],
                      prompt: str, understanding=None,
                      expected: dict | None = None,
                      ctx: _AskContext | None = None) -> tuple[SqlResult, dict[str, Any]]:
        """Verify SQL with the critic; one correction attempt if it fails."""
        verdict: dict[str, Any] = {"ok": True, "issues": [], "warnings": []}
        if not (self.config.ai_flag("critic", True) and result.sql):
            return result, verdict
        verdict = critic.verify_sql(result.sql, question, catalog,
                                    matched_metrics,
                                    understanding=understanding,
                                    expected=expected)
        if verdict["ok"] or (ctx is not None and ctx.llm_only):
            # ablation: critic verdict is recorded, never fed back
            return result, verdict
        try:
            fixed = self.llm.generate_sql(
                system_prompt(self.tenant_id), prompt + "\nCRITIC ISSUES: "
                + "; ".join(verdict["issues"]) + "\nReturn corrected JSON only.")
            if not fixed.sql:
                return result, verdict
            fixed = self._with_sql(fixed, guardrails.validate_sql(fixed.sql))
            new_verdict = critic.verify_sql(fixed.sql, question, catalog,
                                            matched_metrics,
                                            understanding=understanding,
                                            expected=expected)
            if new_verdict["ok"] or len(new_verdict["issues"]) < len(verdict["issues"]):
                return fixed, new_verdict
        except Exception as exc:
            log.warning("critic correction failed, keeping original SQL: %s", exc)
        return result, verdict

    @staticmethod
    def _with_sql(result: SqlResult, sql: str) -> SqlResult:
        from dataclasses import replace
        return replace(result, sql=sql)

    @staticmethod
    def _with_intent(result: SqlResult, intent: Intent) -> SqlResult:
        from dataclasses import replace
        chart = result.chart
        if intent is Intent.CHART and chart is None:
            from ocientai.domain.models import ChartSpec
            chart = ChartSpec("bar", "", "", "")
        return replace(result, intent=intent, chart=chart)

    @staticmethod
    def _answer(result: SqlResult, columns: list[str], rows: list[Any]) -> str:
        if result.intent is Intent.SQL_ONLY:
            return result.explanation or "Here is the SQL."
        if not rows:
            return ("No matching rows found — the result is empty "
                    "(no data matches, or the table is empty).")
        if len(rows) == 1 and len(columns) == 1:
            if rows[0][0] is None:
                return (f"No value for {columns[0].replace('_', ' ')} "
                        f"— the result is empty (no matching rows, "
                        f"or the table is empty).")
            return f"{columns[0].replace('_', ' ')}: {rows[0][0]}"
        top = rows[0]
        return (f"{len(rows)} row(s). Top result: "
                + ", ".join(f"{c}={'— (empty)' if v is None else v}"
                            for c, v in zip(columns, top)) + ".")

    @staticmethod
    def _auto_chart(result: SqlResult, columns: list[str],
                    rows: list[Any]) -> dict | None:
        if result.intent in (Intent.CHART, Intent.COMPARE) and len(columns) >= 2 and rows:
            temporal = any(w in columns[0].lower()
                           for w in ("date", "ts", "time", "month", "day", "year"))
            x_col, y_cols, series_col = insights.chart_axes(columns, rows)
            return {"chart_type": "line" if temporal else "bar",
                    "x": x_col, "y": y_cols[0], "series": y_cols,
                    "series_column": series_col,
                    "title": result.explanation}
        return None

    def _log(self, question: str, out: dict, started: float, session_id: str,
             catalog_version: Any, outcome: str | None = None) -> None:
        if not self.config.scope_flag("log_questions", True):
            return
        q, sql = question, out.get("sql")
        if self.config.scope_flag("redact_literals", False):
            from ocientai.services.history_mining import parameterise
            q, sql = parameterise(q), parameterise(sql) if sql else sql
        self.store.add_history(
            q, out.get("intent", ""), sql, out.get("answer", ""),
            scope=out.get("scope", ""), outcome=outcome or out.get("outcome", ""),
            latency_ms=out.get("latency_ms",
                               round((time.time() - started) * 1000)),
            session_id=session_id, catalog_version=catalog_version)

    def _finish(self, question: str, intent: Intent, sql: str | None, answer: str,
                columns: list[str], rows: list[Any], chart: dict | None,
                warnings: list[str], started: float, **extra: Any) -> dict:
        out = {"intent": intent.value, "sql": sql, "answer": answer,
               "columns": columns, "rows": rows, "chart": chart,
               "warnings": warnings,
               "latency_ms": round((time.time() - started) * 1000), **extra}
        self._log(question, out, started, extra.get("session_id", ""),
                  extra.get("catalog_version", 0))
        return out
