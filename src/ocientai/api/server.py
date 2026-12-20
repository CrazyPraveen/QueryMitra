"""HTTP API (stdlib) + static frontend. FastAPI variant in fastapi_app.py."""
import json
import threading
from collections.abc import Callable
from typing import Any
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ocientai.adapters.embeddings import make_embedder
from ocientai.adapters.factory import make_db_adapter
from ocientai.adapters.http_llm import make_llm_provider
from ocientai.config import AppConfig
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services import pipeline
from ocientai.services.chat import ChatEngine
from ocientai.services import drift as drift_svc
from ocientai.services import router as router_svc
from ocientai.services import security
from ocientai.services.store import Store
from ocientai.core.logging_setup import get_logger
from ocientai.core.util import env_get, error_payload
log = get_logger('api')

STATIC = Path(__file__).parent.parent / "static" / "index.html"


class App:
    """Framework-free application core; both HTTP layers call this."""

    def __init__(self, config: AppConfig, db_path: str | None = None, adapter_name: str | None = None):
        self.config = config
        self.store = Store(config.store_path)
        # an explicit local db path implies sqlite unless an adapter is named
        self.adapter = make_db_adapter(adapter_name or ("sqlite" if db_path else config.default_adapter),
                                       db_path)
        from ocientai.adapters.pool import pooled_adapter
        self.adapter = pooled_adapter(
            self.adapter, int(config.perf_flag("pool_size", 4)),
            float(config.perf_flag("pool_timeout_seconds", 10)))
        embedder = make_embedder(config)
        if embedder is not None:
            embedder.batch_size = int(config.perf_flag("embedding_batch_size", 64))
        self._llm = make_llm_provider(config.llm)
        self._embedder = embedder
        self.engine = ChatEngine(self.adapter, self.store,
                                 self._llm, config,
                                 embedder=embedder,
                                 escalation_llm=router_svc.make_escalation_llm(config))
        # bounded chat concurrency: backpressure instead of thread pile-up
        self._chat_slots = threading.BoundedSemaphore(
            max(1, int(config.perf_flag("max_concurrent_questions", 8))))
        from ocientai.services.tenants import TenantRegistry
        self.tenants = TenantRegistry(config.store_path)
        self._tenant_views: dict[str, Any] = {}
        self.scheduler = None
        self.tenant_id = "default"
        if config.perf_flag("prewarm", True):
            log.info("prewarm %s", self.store.prewarm())

    def tenant_view(self, tenant_id: str = "default") -> "App":
        """Tenant-scoped view: own store file + engine, shared adapter/LLM."""
        if tenant_id in ("", "default"):
            return self
        view = self._tenant_views.get(tenant_id)
        if view is None:
            view = object.__new__(App)
            view.config = self.config
            from ocientai.adapters.factory import make_tenant_adapter
            from ocientai.adapters.pool import pooled_adapter
            tenant_settings = self.tenants.budgets(tenant_id)
            routed = make_tenant_adapter(tenant_settings, fallback=self.adapter)
            view.adapter = routed if routed is self.adapter else pooled_adapter(
                routed, int(self.config.perf_flag("pool_size", 4)),
                float(self.config.perf_flag("pool_timeout_seconds", 10)))
            view.store = Store(self.config.store_path, tenant_id=tenant_id)
            view.engine = ChatEngine(
                view.adapter, view.store, self._llm, self.config,
                embedder=self._embedder,
                escalation_llm=router_svc.make_escalation_llm(self.config))
            view._chat_slots = self._chat_slots
            view.tenants, view._tenant_views = self.tenants, self._tenant_views
            view._llm, view._embedder = self._llm, self._embedder
            view.scheduler = None
            view.tenant_id = tenant_id
            self._tenant_views[tenant_id] = view
        return view

    def chat(self, question: str, session_id: str = "", role: str | None = None,
             page: int | None = None, page_size: int | None = None,
             tenant_id: str = "default") -> dict:
        view = self.tenant_view(tenant_id)
        if view is not self:
            return view.chat(question, session_id=session_id, role=role,
                             page=page, page_size=page_size)
        tid = getattr(self.store, "tenant_id", "default")
        self.tenants.check_budget(tid)  # BudgetExceeded -> HTTP 429
        with self._chat_slots:
            result = self.engine.ask(question, session_id=session_id, role=role)
        tokens = int(result["cost"].get("tokens") or 0) \
            if isinstance(result.get("cost"), dict) else 0
        result["tenant_id"] = tid
        result["usage"] = self.tenants.record_usage(tid, tokens=tokens)
        if page is not None and result.get("rows") is not None:
            from ocientai.services.export import paginate
            paged = paginate(result["rows"], page,
                             page_size or int(self.config.perf_flag("page_size", 100)))
            result = {**result, "rows": paged["rows"],
                      "pagination": {k: v for k, v in paged.items() if k != "rows"}}
        return result

    def health(self) -> dict:
        return {"status": "ok", "adapter": self.adapter.name,
                "llm_provider": self.config.llm.provider,
                "llm_model": self.config.llm.model,
                "mock_mode": self.config.llm.provider == "mock"}

    def readiness(self) -> dict:
        checks = {}
        try:
            self.store.conn.execute("SELECT 1").fetchone()
            checks["store"] = True
        except Exception as exc:
            log.warning("readiness store check failed: %s", exc)
            checks["store"] = False
        catalog = self.store.load_catalog()
        checks["catalog"] = bool(catalog and catalog.tables)
        checks["adapter"] = bool(getattr(self.adapter, "name", ""))
        return {"ready": all(checks.values()), "checks": checks,
                "catalog_version": self.store.catalog_version()}

    def export_rows(self, body: dict) -> tuple[list[str], list[list[Any]], str]:
        """(columns, rows, format) for streaming export; SQL is validated
        read-only and row-capped, or a question is answered first."""
        fmt = body.get("format", "csv")
        limit = int(self.config.perf_flag("export_row_limit", 100000))
        if body.get("sql"):
            from ocientai.services import guardrails
            sql = guardrails.apply_limit(
                guardrails.validate_sql(body["sql"]), limit,
                getattr(self.adapter, "dialect", "ansi"))
            columns, rows = self.adapter.execute_readonly(
                sql, limit, self.config.query_timeout_seconds)
            return columns, [list(r) for r in rows], fmt
        result = self.chat(body["question"], session_id=body.get("session_id", ""),
                           role=body.get("role"))
        return result.get("columns", []), result.get("rows", []), fmt

    def run(self, kind: str) -> dict:
        if kind == "metadata":
            catalog = pipeline.run_metadata(self.adapter, self.store)
            return {"tables": len(catalog.tables)}
        if kind == "profiling":
            catalog = pipeline.run_profiling(self.adapter, self.store, self.config)
            return {"tables": len(catalog.tables), "joins": len(catalog.joins)}
        if kind == "glossary":
            terms = pipeline.run_glossary(self.store, adapter=self.adapter,
                                          config=self.config)
            return {"glossary_terms": len(terms),
                    "examples_by_table": self.store.examples_by_table()}
        if kind == "all":
            return pipeline.run_all(self.adapter, self.store, self.config)
        raise ValueError(f"unknown run kind: {kind}")

    def refresh(self, scope: str, table: str, column: str | None = None) -> dict:
        """Granular refresh: one table, one column, or values only."""
        if scope == "table":
            return pipeline.refresh_table(self.adapter, self.store, self.config, table)
        if scope == "column":
            if not column:
                raise ValueError("column refresh needs a column name")
            return pipeline.refresh_column(self.adapter, self.store, self.config,
                                           table, column)
        if scope == "values":
            return pipeline.refresh_values(self.adapter, self.store, self.config,
                                           table, column)
        raise ValueError(f"unknown refresh scope: {scope}")

    def mine_history(self) -> dict:
        from ocientai.services.history_mining import mine_history
        llm = self.engine.llm if self.config.llm.provider != "mock" else None
        return mine_history(self.adapter, self.store, self.config, llm=llm)

    def ui_config(self) -> dict:
        from ocientai.services.rules_config import load_rules
        return load_rules("ui", getattr(self, "tenant_id", "default"))

    def suggestions(self, limit: int = 8) -> dict:
        from ocientai.services.suggestions import build_suggestions
        return build_suggestions(self.store, limit)

    def preflight(self) -> dict:
        from ocientai.services.preflight import run_preflight
        return run_preflight(self.adapter, self.store, self.config)

    def onboard(self, tenant_id: str, budgets: dict | None = None,
                golden: list[dict] | None = None) -> dict:
        from ocientai.services.onboarding import onboard_tenant
        return onboard_tenant(self, tenant_id, budgets=budgets, golden=golden)

    def accuracy(self, run: bool = False) -> dict:
        from ocientai.services import accuracy as acc
        if run:
            return acc.run_golden(self.engine, self.store, self.adapter,
                                  self.config)
        return acc.dashboard(self.store)

    def catalog(self) -> dict:
        catalog = self.store.load_catalog()
        return asdict(catalog) if catalog else {"tables": [], "joins": []}

    def glossary(self) -> list[dict]:
        return [asdict(t) for t in self.store.load_glossary()]

    def upsert_term(self, payload: dict) -> dict:
        """Human glossary edit/add; validated, source=human so auto
        regeneration (Run Glossary) never overwrites it."""
        name = str(payload.get("term") or "").strip()
        if not name or len(name) > 120:
            raise ValueError("term is required (max 120 chars)")
        synonyms = payload.get("synonyms", [])
        if isinstance(synonyms, str):
            synonyms = [s.strip() for s in synonyms.split(",") if s.strip()]
        if not isinstance(synonyms, list) or \
                not all(isinstance(s, str) and s.strip() for s in synonyms):
            raise ValueError("synonyms must be a list of non-empty strings")
        kind = str(payload.get("kind") or "term")
        if kind not in ("term", "metric", "entity"):
            raise ValueError("kind must be term, metric or entity")
        term = GlossaryTerm(
            term=name, definition=str(payload.get("definition") or "")[:2000],
            synonyms=[s.strip()[:120] for s in synonyms[:50]],
            maps_to=str(payload.get("maps_to") or "")[:500], kind=kind)
        return asdict(self.store.upsert_term(term))

    def upsert_metric(self, payload: dict) -> dict:
        """Human metric edit/add; validated, source=human so auto
        regeneration never overwrites it. Expression must be a plain
        aggregate expression -- no statements, no DDL/DML keywords."""
        import re
        name = str(payload.get("name") or "").strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]{0,79}", name):
            raise ValueError("metric name must start with a letter "
                             "(letters, digits, _ or space, max 80 chars)")
        expression = str(payload.get("expression") or "").strip()
        if not expression or len(expression) > 1000 or ";" in expression or \
                re.search(r"\b(insert|update|delete|drop|alter|create|"
                          r"truncate|grant|merge|copy)\b", expression, re.I):
            raise ValueError("expression is required and must be a single "
                             "read-only aggregate expression")
        metric = {"name": name, "expression": expression,
                  "definition": str(payload.get("definition") or "")[:2000],
                  "synonyms": [str(s).strip()[:120] for s in
                               (payload.get("synonyms") or [])
                               if str(s).strip()][:50]
                  if isinstance(payload.get("synonyms") or [], list) else []}
        return self.store.upsert_metric(metric)

    def improvements_report(self) -> dict:
        from ocientai.services import improvements as imp
        catalog = self.store.load_catalog()
        if not catalog:
            return {"catalog": None, "note": "Run All first"}
        return {"profile_quality": imp.profile_quality(catalog),
                "lineage": imp.lineage(catalog, self.store.load_glossary(), self.store.load_metrics()),
                "glossary_conflicts": imp.glossary_conflicts(self.store.load_glossary(), self.store.load_metrics()),
                "benchmark": imp.benchmark_summary(self.store),
                "intent_calibration": imp.intent_calibration(self.store.feedback_rows()),
                "history_threshold": imp.history_threshold_suggestion(self.store.history_candidates()),
                "cache_tuning": imp.cache_tuning(ttl_seconds=int(self.config.ai_flag("cache_ttl_seconds", 3600))),
                "scheduler_history": self.store.scheduler_history()}

    def semantic_export(self) -> dict:
        from ocientai.services import improvements as imp
        catalog = self.store.load_catalog()
        if not catalog: raise ValueError("Run All first")
        return imp.semantic_export(catalog, self.store.load_glossary(), self.store.load_metrics())

    def semantic_import(self, payload: dict) -> dict:
        """Import glossary/metrics from a semantic export; returns diff.
        Catalog tables are not overwritten (source DB stays truth)."""
        from ocientai.services import improvements as imp
        before = self.semantic_export()
        for g in payload.get("glossary", []):
            self.upsert_term(g)
        for m in payload.get("metrics", []):
            self.upsert_metric(m)
        return {"diff": imp.semantic_diff(before, self.semantic_export()),
                "imported_glossary": len(payload.get("glossary", [])),
                "imported_metrics": len(payload.get("metrics", []))}


def _learn_from_correction(store, question: str, corrected: str):
    """Single-token wording correction -> tenant-local synonym.
    e.g. 'sales by city' corrected to 'revenue by city' learns sales->revenue."""
    a = question.lower().strip(" ?").split()
    b = corrected.lower().strip(" ?").split()
    if len(a) != len(b):
        return None
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) != 1:
        return None
    return store.learn_synonym(diffs[0][0], diffs[0][1])


class _Handler(BaseHTTPRequestHandler):
    """Table-driven router: exact-path tables + prefix routes, with

    app: App  # set per-instance-class by make_handler
    limiter: security.RateLimiter
    small handler methods for the non-trivial endpoints."""

    def log_message(self, format: str, *args: object) -> None:
        log.debug("http %s", format % args if args else format)

    def _cors_origin(self) -> str | None:
        """Allowed CORS origin for cross-site UIs (GitHub Pages -> backend).

        OA_CORS_ORIGINS: comma list, default "*" (API key still enforced).
        Set it to your Pages origin in production to tighten this."""
        origin = self.headers.get("Origin")
        if not origin:
            return None
        allowed = [o.strip() for o in env_get("CORS_ORIGINS", "*").split(",")]
        return origin if ("*" in allowed or origin in allowed) else None

    def _send_cors(self) -> None:
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self) -> None:  # CORS preflight, no auth
        self.send_response(204)
        self._send_cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, X-API-Key, Authorization, X-Tenant-Id, X-Tenant-Key")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, payload: object, status: int = 200,
              content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _t(self) -> App:
        """Tenant-scoped app view for this request (default if no header)."""
        return self.app.tenant_view(getattr(self, "_tenant_id", "default"))

    def _gate(self) -> bool:
        """Auth + rate limit + audit for /api/* (health stays public)."""
        path = urlparse(self.path).path
        if path.startswith("/api/v1/"):
            self.path = "/api/" + path[len("/api/v1/"):]
            path = urlparse(self.path).path
        if path in ("/api/health", "/api/ready", "/metrics") or \
                not path.startswith("/api/"):
            return True
        client = self.client_address[0]
        status = 200
        self._tenant_id = "default"
        try:
            from ocientai.services.sso import sso_config, validate_bearer
            auth = self.headers.get("Authorization", "")
            if sso_config(self.app.config)["enabled"] and auth.startswith("Bearer "):
                verdict = validate_bearer(auth[7:], self.app.config)
                if not verdict["ok"]:
                    raise PermissionError(verdict["error"])
                self._sso = verdict
                self._tenant_id = verdict.get("tenant_id") or "default"
            else:
                self._tenant_id = self.app.tenants.authenticate(
                    self.headers.get("X-Tenant-Id"),
                    self.headers.get("X-Tenant-Key"))
        except Exception:
            status = 403
        if status == 200 and not security.check_api_key(self.app.config.api_key,
                                      security.extract_api_key(self.headers)):
            status = 401
        elif status == 200 and not self.limiter.allow(client):
            status = 429
        if self.app.config.audit_log:  # audit BEFORE responding (no race)
            self._t().store.add_audit(client, f"{self.command} {self.path}", status)
        if status == 403:
            self._send({"error": "invalid tenant id/key"}, 403)
        elif status == 401:
            self._send({"error": "unauthorized"}, 401)
        elif status == 429:
            self._send({"error": "rate limit exceeded"}, 429)
        return status == 200

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    # --- GET handlers ---
    def _get_index(self) -> None:
        self._send(STATIC.read_bytes(), content_type="text/html")

    def _get_ready(self) -> None:
        ready = self._t().readiness()
        self._send(ready, 200 if ready["ready"] else 503)

    def _get_metrics_text(self) -> None:
        from ocientai.services.automation import prometheus_metrics
        self._send(prometheus_metrics(self._t().store, self._t().adapter.name).encode(),
                   content_type="text/plain; version=0.0.4")

    def _get_digest(self) -> None:
        from ocientai.services.audit import report_digest
        self._send(report_digest(self._t().store, self.app.config))

    def _get_glossary_conflicts(self) -> None:
        from ocientai.services.audit import synonym_conflicts
        self._send(synonym_conflicts(self._t().store.load_glossary(),
                                     self._t().store.load_metrics()))

    def _get_osi(self) -> None:
        from ocientai.services.audit import export_osi_yaml
        self._send(export_osi_yaml(self._t().store.load_catalog(),
                                   self._t().store.load_glossary(),
                                   self._t().store.load_metrics()).encode(),
                   content_type="text/yaml")

    def _get_canary(self) -> None:
        from ocientai.services import future as future_svc
        session = self.path.split("session=")[-1] if "session=" in self.path else ""
        self._send(future_svc.canary_resolve(self.app.config, session))

    def _get_eval_report(self) -> None:
        from ocientai.services.eval import regression_report
        self._send(regression_report(self._t().store))

    def _get_routes(self) -> dict[str, Callable[[], None]]:
        send = self._send
        return {
            "/": self._get_index,
            "/index.html": self._get_index,
            "/api/health": lambda: send(self._t().health()),
            "/api/ready": self._get_ready,
            "/metrics": self._get_metrics_text,
            "/api/catalog": lambda: send(self._t().catalog()),
            "/api/suggestions": lambda: send(self._t().suggestions()),
            "/api/ui-config": lambda: send(self._t().ui_config()),
            "/api/preflight": lambda: send(self._t().preflight()),
            "/api/glossary": lambda: send(self._t().glossary()),
            "/api/audit": lambda: send(self._t().store.audit()),
            "/api/history": lambda: send(self._t().store.history()),
            "/api/question-analytics": lambda: send(self._t().store.question_analytics()),
            "/api/metrics": lambda: send(self._t().store.load_metrics()),
            "/api/active-learning": lambda: send(self._t().store.active_learning_queue()),
            "/api/history/candidates": lambda: send(self._t().store.history_candidates()),
            "/api/saved-questions": lambda: send(self._t().store.saved_questions()),
            "/api/digest": self._get_digest,
            "/api/glossary/conflicts": self._get_glossary_conflicts,
            "/api/osi": self._get_osi,
            "/api/alerts": lambda: send(self._t().store.alerts()),
            "/api/eval-report": self._get_eval_report,
            "/api/accuracy": lambda: send(self._t().accuracy()),
            "/api/tenants": lambda: send(self.app.tenants.list()),
            "/api/usage": lambda: send(self.app.tenants.usage_summary(
                getattr(self, "_tenant_id", "default"))),
            "/api/tenant-metrics": self._get_tenant_metrics,
            "/api/openapi.json": lambda: send(self._openapi()),
            "/api/improvements": lambda: send(self._t().improvements_report()),
            "/api/benchmark": lambda: send(__import__("ocientai.services.improvements", fromlist=["benchmark_summary"]).benchmark_summary(self._t().store)),
            "/api/semantic/export": lambda: send(self._t().semantic_export()),
            "/api/glossary/versions": lambda: send(self._t().store.glossary_versions()),
            "/api/synonym-proposals": lambda: send(self._t().store.synonym_proposals()),
            "/api/documents": lambda: send([{"id": d["id"], "title": d["title"]} for d in self._t().store.documents()]),
            "/api/scheduled-answers": lambda: send(self._t().store.scheduled_answers()),
            "/api/scheduler/history": lambda: send(self._t().store.scheduler_history()),
            "/api/embed/widget": lambda: send(__import__("ocientai.services.improvements", fromlist=["embed_widget_html"]).embed_widget_html().encode(), content_type="text/html"),
        }

    def _openapi(self) -> dict:
        from ocientai.services.improvements import openapi_spec
        routes = [("GET", p) for p in self._get_routes()] + \
                 [("POST", p) for p in self._post_routes()] + \
                 [("PUT", "/api/glossary"), ("PUT", "/api/metrics")]
        return openapi_spec(routes)

    def _get_tenant_metrics(self) -> None:
        """Per-tenant observability: usage/budgets + accuracy +
        question analytics in one call (tenant-isolated)."""
        tenant_id = getattr(self, "_tenant_id", "default")
        self._send({
            "tenant_id": tenant_id,
            "usage": self.app.tenants.usage_summary(tenant_id),
            "accuracy": self._t().accuracy(),
            "questions": self._t().store.question_analytics(),
        })

    # --- POST handlers ---
    def _post_run(self) -> None:
        self._send(self._t().run(self.path.rsplit("/", 1)[-1]))

    def _post_chat(self) -> None:
        body = self._body()
        self._send(self._t().chat(body["question"],
                            session_id=body.get("session_id", ""),
                            role=body.get("role"),
                            page=body.get("page"),
                            page_size=body.get("page_size")))

    def _post_refresh(self) -> None:
        parts = [p for p in self.path.split("/") if p][2:]
        # /api/refresh/table/{t} | /column/{t}/{c} | /values/{t}[/{c}]
        scope = parts[0] if parts else ""
        table = parts[1] if len(parts) > 1 else ""
        column = parts[2] if len(parts) > 2 else None
        if not table:
            body = self._body()
            scope, table, column = (body.get("scope", scope),
                                    body.get("table", ""),
                                    body.get("column"))
        self._send(self._t().refresh(scope, table, column))

    def _post_history_candidate(self) -> None:
        parts = [p for p in self.path.split("/") if p]
        candidate_id, action = int(parts[3]), parts[4]
        if action not in ("approve", "reject"):
            raise ValueError(f"unknown action: {action}")
        self._send(self._t().store.decide_history_candidate(
            candidate_id, approve=action == "approve"))

    def _post_anomaly_check(self) -> None:
        from ocientai.services.watcher import check_anomalies
        body = self._body() if int(self.headers.get("Content-Length") or 0) else {}
        self._send(check_anomalies(self._t().adapter, self._t().store, self.app.config,
                                   update_baseline=bool(body.get("update_baseline"))))

    def _post_drift(self) -> None:
        self._send(drift_svc.check_drift(self._t().adapter, self._t().store, self.app.config))

    def _post_active_learning_label(self) -> None:
        body = self._body()
        self._send(self._t().store.label_active_learning(
            int(body["id"]), body["label_sql"]))

    def _post_voice(self) -> None:
        from ocientai.adapters.voice import make_voice
        stt, tts = make_voice(self.app.config)
        if stt is None:
            self._send({"error": "voice disabled in config [ai] voice_enabled"}, 400)
        else:
            body = self._body()
            text = stt.transcribe(body.get("text", "").encode(),
                                  body.get("language", "en"))
            result = self._t().engine.ask(text, session_id=body.get("session_id", ""))
            result["spoken"] = tts.synthesise(
                result["answer"], body.get("language", "en")).decode()
            self._send(result)

    def _post_saved_question(self) -> None:
        body = self._body()
        self._send(self._t().store.save_question(
            body.get("name", body["question"][:60]),
            body["question"], body.get("sql", "")))

    def _post_osi_import(self) -> None:
        from ocientai.services.audit import import_osi_yaml
        body = self._body()
        self._send(import_osi_yaml(body.get("yaml", "")))

    def _post_feedback(self) -> None:
        body = self._body()
        verdict = {"ok": True, "flags": []}
        if self.app.config.future_flag("feedback_poisoning_check", True):
            from ocientai.services import future as future_svc
            verdict = future_svc.feedback_poisoning_check(
                self._t().store, body["question"], int(body["rating"]))
        learned = None
        if verdict["ok"]:
            self._t().store.add_feedback(body["question"], body.get("sql", ""),
                                   int(body["rating"]))
            if body.get("correction_sql"):
                self._t().store.add_example(body["question"],
                                            body["correction_sql"],
                                            source="feedback")
            syn = body.get("synonym") or {}
            if syn.get("word") and syn.get("canonical"):
                learned = self._t().store.learn_synonym(
                    syn["word"], syn["canonical"])
            elif body.get("corrected_question"):
                learned = _learn_from_correction(
                    self._t().store, body["question"],
                    body["corrected_question"])
        self._send({"status": "ok" if verdict["ok"] else "quarantined",
                    "synonym_learned": learned, **verdict})

    def _post_tenant(self) -> None:
        body = self._body()
        self._send(self.app.tenants.create(body["tenant_id"],
                                           body.get("budgets")), 201)

    def _post_onboarding(self) -> None:
        body = self._body()
        self._send(self.app.onboard(body["tenant_id"], body.get("budgets"),
                                    body.get("golden")), 201)

    def _post_golden(self) -> None:
        body = self._body()
        cases = body.get("golden") or [body]
        self._send([self._t().store.add_golden(
            c["question"], c.get("gold_sql"), c.get("expect", "rows"))
            for c in cases], 201)

    def _post_python_sandbox(self) -> None:
        from ocientai.services.improvements import python_sandbox
        body = self._body()
        self._send(python_sandbox(body.get("expression", ""), body.get("columns", []),
                                  body.get("rows", []),
                                  enabled=bool(self.app.config.improvement_flag("python_sandbox", False))))

    def _post_chart_export(self) -> None:
        from ocientai.services.improvements import chart_export_svg
        body = self._body()
        if body.get("format", "svg") == "svg":
            self._send(chart_export_svg(body.get("columns", []), body.get("rows", []),
                                        body.get("title", "")).encode(),
                       content_type="image/svg+xml")
        else:
            self._send({"columns": body.get("columns", []), "rows": body.get("rows", [])})

    def _post_synonym_proposal(self) -> None:
        body = self._body(); self._send(self._t().store.propose_synonym(body["word"], body["canonical"]), 201)
    def _post_document(self) -> None:
        body = self._body(); self._send(self._t().store.add_document(body.get("title", ""), body.get("text", "")), 201)
    def _post_document_search(self) -> None:
        from ocientai.services.improvements import document_search
        body = self._body(); self._send(document_search(body.get("query", ""), self._t().store.documents()))
    def _post_scheduled_answer(self) -> None:
        body = self._body()
        self._send(self._t().store.schedule_answer(body.get("name", ""), body.get("question", ""),
                   body.get("cron", ""), body.get("channel", "webhook"), body.get("destination", "")), 201)
    def _post_synonym_decide(self) -> None:
        parts = [x for x in self.path.split("/") if x]
        self._send(self._t().store.decide_synonym_proposal(int(parts[2]), parts[3] == "approve"))

    def _post_loadtest(self) -> None:
        from ocientai.services.loadtest import run_loadtest
        body = self._body()
        self._send(run_loadtest(
            self.app, users=int(body.get("users", 20)),
            questions_per_user=int(body.get("questions_per_user", 4)),
            questions=body.get("questions"),
            tenant_id=getattr(self, "_tenant_id", "default")))

    def _post_routes(self) -> dict[str, Callable[[], None]]:
        return {
            "/api/chat": self._post_chat,
            "/api/chat/stream": lambda: self._chat_stream(self._body()),
            "/api/export": lambda: self._export(self._body()),
            "/api/history/mine": lambda: self._send(self._t().mine_history()),
            "/api/anomaly-check": self._post_anomaly_check,
            "/api/drift": self._post_drift,
            "/api/active-learning/label": self._post_active_learning_label,
            "/api/voice": self._post_voice,
            "/api/saved-questions": self._post_saved_question,
            "/api/osi/import": self._post_osi_import,
            "/api/feedback": self._post_feedback,
            "/api/tenants": self._post_tenant,
            "/api/onboarding": self._post_onboarding,
            "/api/golden": self._post_golden,
            "/api/accuracy/run": lambda: self._send(self._t().accuracy(run=True)),
            "/api/loadtest": self._post_loadtest,
            "/api/semantic/import": lambda: self._send(self._t().semantic_import(self._body())),
            "/api/synonym-proposals": self._post_synonym_proposal,
            "/api/documents": self._post_document,
            "/api/documents/search": self._post_document_search,
            "/api/scheduled-answers": self._post_scheduled_answer,
            "/api/python-sandbox": self._post_python_sandbox,
            "/api/chart/export": self._post_chart_export,
        }

    def _dispatch(self, exact: dict[str, Callable[[], None]],
                  prefix: tuple[tuple[str, Callable[[], None]], ...]) -> None:
        handler = exact.get(self.path)
        if handler is None:
            handler = next((fn for pfx, fn in prefix
                            if self.path.startswith(pfx)), None)
        if handler is None:
            self._send({"error": "not found"}, 404)
        else:
            handler()

    def do_GET(self) -> None:
        if not self._gate():
            return
        self.path = urlparse(self.path).path
        try:
            self._dispatch(self._get_routes(),
                           (("/api/canary", self._get_canary),))
        except Exception as exc:
            log.exception("request failed: %s %s", self.command, self.path)
            self._send(error_payload(exc), getattr(exc, "status", 500))

    def do_POST(self) -> None:
        if not self._gate():
            return
        try:
            self._dispatch(self._post_routes(), (
                ("/api/run/", self._post_run),
                ("/api/refresh/", self._post_refresh),
                ("/api/history/candidates/", self._post_history_candidate),
                ("/api/synonym-proposals/", self._post_synonym_decide),
            ))
        except Exception as exc:
            log.exception("request failed: %s %s", self.command, self.path)
            self._send(error_payload(exc), getattr(exc, "status", 500))

    def _chat_stream(self, body: dict) -> None:
        """Server-Sent Events: status -> result -> done."""
        self.send_response(200)
        self._send_cors()
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(event: str, payload: object) -> None:
            self.wfile.write(f"event: {event}\n".encode())
            self.wfile.write(b"data: " + json.dumps(
                payload, default=str).encode() + b"\n\n")
            self.wfile.flush()
        emit("status", {"stage": "thinking"})
        try:
            result = self._t().chat(body["question"],
                              session_id=body.get("session_id", ""),
                              role=body.get("role"))
            # token deltas for progressive rendering ([scale] stream_tokens);
            # provider-level token streaming: adapters.http_llm stream_sql
            if self.app.config.scale_flag("stream_tokens", True):
                text = str(result.get("answer") or "")
                for i in range(0, len(text), 24):
                    emit("delta", {"text": text[i:i + 24]})
            emit("result", result)
        except Exception as exc:
            emit("error", error_payload(exc))
        emit("done", {})

    def _export(self, body: dict) -> None:
        from ocientai.services.export import EXPORTERS
        columns, rows, fmt = self._t().export_rows(body)
        exporter, content_type = EXPORTERS.get(fmt, EXPORTERS["csv"])
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Disposition",
                         f'attachment; filename="ocientai-export.{fmt}"')
        self.end_headers()  # no Content-Length: streamed chunk by chunk
        for chunk in exporter(columns, rows):
            self.wfile.write(chunk.encode())
            self.wfile.flush()

    def do_PUT(self) -> None:
        if not self._gate():
            return
        try:
            self._dispatch(
                {"/api/glossary": lambda: self._send(self._t().upsert_term(self._body())),
                 "/api/metrics": lambda: self._send(self._t().upsert_metric(self._body()))},
                ())
        except ValueError as exc:  # validation -> 400, not 500
            self._send({"error": str(exc), "code": "validation_error"}, 400)
        except Exception as exc:
            log.exception("request failed: %s %s", self.command, self.path)
            self._send(error_payload(exc), 500)


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    """Bind an App (+ its rate limiter) to the table-driven _Handler."""
    return type("Handler", (_Handler,),
                {"app": app,
                 "limiter": security.RateLimiter(app.config.rate_limit_per_minute)})


def serve(config: AppConfig, db_path: str | None, host: str, port: int,
          adapter_name: str | None = None) -> None:
    app = App(config, db_path, adapter_name)
    if config.automation_flag("scheduler_enabled", False):
        from ocientai.services.automation import build_scheduler
        app.scheduler = build_scheduler(app).start()
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    print(f"OcientAI on http://{host}:{port} (adapter={app.adapter.name}, "
          f"llm={config.llm.provider}/{config.llm.model})")
    server.serve_forever()
