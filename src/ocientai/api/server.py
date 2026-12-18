"""HTTP API (stdlib) + static frontend. FastAPI variant in fastapi_app.py."""
import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
from ocientai.core.util import error_payload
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
        self.engine = ChatEngine(self.adapter, self.store,
                                 make_llm_provider(config.llm), config,
                                 embedder=embedder,
                                 escalation_llm=router_svc.make_escalation_llm(config))
        # bounded chat concurrency: backpressure instead of thread pile-up
        self._chat_slots = threading.BoundedSemaphore(
            max(1, int(config.perf_flag("max_concurrent_questions", 8))))
        self.scheduler = None
        if config.perf_flag("prewarm", True):
            log.info("prewarm %s", self.store.prewarm())

    def chat(self, question: str, session_id: str = "", role=None,
             page: int | None = None, page_size: int | None = None) -> dict:
        with self._chat_slots:
            result = self.engine.ask(question, session_id=session_id, role=role)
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
                "llm_model": self.config.llm.model}

    def readiness(self) -> dict:
        checks = {}
        try:
            self.store.conn.execute("SELECT 1").fetchone()
            checks["store"] = True
        except Exception:
            checks["store"] = False
        catalog = self.store.load_catalog()
        checks["catalog"] = bool(catalog and catalog.tables)
        checks["adapter"] = bool(getattr(self.adapter, "name", ""))
        return {"ready": all(checks.values()), "checks": checks,
                "catalog_version": self.store.catalog_version()}

    def export_rows(self, body: dict):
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

    def catalog(self) -> dict:
        catalog = self.store.load_catalog()
        return asdict(catalog) if catalog else {"tables": [], "joins": []}

    def glossary(self) -> list[dict]:
        return [asdict(t) for t in self.store.load_glossary()]

    def upsert_term(self, payload: dict) -> dict:
        term = GlossaryTerm(term=payload["term"], definition=payload.get("definition", ""),
                            synonyms=payload.get("synonyms", []),
                            maps_to=payload.get("maps_to", ""), kind=payload.get("kind", "term"))
        return asdict(self.store.upsert_term(term))


def make_handler(app: App):
    limiter = security.RateLimiter(app.config.rate_limit_per_minute)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send(self, payload, status=200, content_type="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _gate(self) -> bool:
            """Auth + rate limit + audit for /api/* (health stays public)."""
            path = urlparse(self.path).path
            if path in ("/api/health", "/api/ready", "/metrics") or \
                    not path.startswith("/api/"):
                return True
            client = self.client_address[0]
            status = 200
            if not security.check_api_key(app.config.api_key,
                                          security.extract_api_key(self.headers)):
                status = 401
            elif not limiter.allow(client):
                status = 429
            if app.config.audit_log:  # audit BEFORE responding (no race)
                app.store.add_audit(client, f"{self.command} {self.path}", status)
            if status == 401:
                self._send({"error": "unauthorized"}, 401)
            elif status == 429:
                self._send({"error": "rate limit exceeded"}, 429)
            return status == 200

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self):
            if not self._gate():
                return
            self.path = urlparse(self.path).path
            try:
                if self.path in ("/", "/index.html"):
                    self._send(STATIC.read_bytes(), content_type="text/html")
                elif self.path == "/api/health":
                    self._send(app.health())
                elif self.path == "/api/ready":
                    ready = app.readiness()
                    self._send(ready, 200 if ready["ready"] else 503)
                elif self.path == "/metrics":
                    from ocientai.services.automation import prometheus_metrics
                    self._send(prometheus_metrics(app.store, app.adapter.name).encode(),
                               content_type="text/plain; version=0.0.4")
                elif self.path == "/api/catalog":
                    self._send(app.catalog())
                elif self.path == "/api/glossary":
                    self._send(app.glossary())
                elif self.path == "/api/audit":
                    self._send(app.store.audit())
                elif self.path == "/api/history":
                    self._send(app.store.history())
                elif self.path == "/api/question-analytics":
                    self._send(app.store.question_analytics())
                elif self.path == "/api/metrics":
                    self._send(app.store.load_metrics())
                elif self.path == "/api/active-learning":
                    self._send(app.store.active_learning_queue())
                elif self.path == "/api/history/candidates":
                    self._send(app.store.history_candidates())
                elif self.path == "/api/saved-questions":
                    self._send(app.store.saved_questions())
                elif self.path == "/api/digest":
                    from ocientai.services.audit import report_digest
                    self._send(report_digest(app.store, app.config))
                elif self.path == "/api/glossary/conflicts":
                    from ocientai.services.audit import synonym_conflicts
                    self._send(synonym_conflicts(app.store.load_glossary(),
                                                 app.store.load_metrics()))
                elif self.path == "/api/osi":
                    from ocientai.services.audit import export_osi_yaml
                    self._send(export_osi_yaml(app.store.load_catalog(),
                                               app.store.load_glossary(),
                                               app.store.load_metrics()).encode(),
                               content_type="text/yaml")
                elif self.path == "/api/alerts":
                    self._send(app.store.alerts())
                elif self.path.startswith("/api/canary"):
                    from ocientai.services import future as future_svc
                    session = self.path.split("session=")[-1] if "session=" in self.path else ""
                    self._send(future_svc.canary_resolve(app.config, session))
                elif self.path == "/api/eval-report":
                    from ocientai.services.eval import regression_report
                    self._send(regression_report(app.store))
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as exc:
                log.exception("request failed: %s %s", self.command, self.path)
                self._send(error_payload(exc), 500)

        def do_POST(self):
            if not self._gate():
                return
            try:
                if self.path.startswith("/api/run/"):
                    self._send(app.run(self.path.rsplit("/", 1)[-1]))
                elif self.path == "/api/chat":
                    body = self._body()
                    self._send(app.chat(body["question"],
                                        session_id=body.get("session_id", ""),
                                        role=body.get("role"),
                                        page=body.get("page"),
                                        page_size=body.get("page_size")))
                elif self.path == "/api/chat/stream":
                    self._chat_stream(self._body())
                elif self.path == "/api/export":
                    self._export(self._body())
                elif self.path.startswith("/api/refresh/"):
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
                    self._send(app.refresh(scope, table, column))
                elif self.path == "/api/history/mine":
                    self._send(app.mine_history())
                elif self.path.startswith("/api/history/candidates/"):
                    parts = [p for p in self.path.split("/") if p]
                    candidate_id, action = int(parts[3]), parts[4]
                    if action not in ("approve", "reject"):
                        raise ValueError(f"unknown action: {action}")
                    self._send(app.store.decide_history_candidate(
                        candidate_id, approve=action == "approve"))
                elif self.path == "/api/anomaly-check":
                    from ocientai.services.watcher import check_anomalies
                    body = self._body() if int(self.headers.get("Content-Length") or 0) else {}
                    self._send(check_anomalies(app.adapter, app.store, app.config,
                                               update_baseline=bool(body.get("update_baseline"))))
                elif self.path == "/api/drift":
                    self._send(drift_svc.check_drift(app.adapter, app.store, app.config))
                elif self.path == "/api/active-learning/label":
                    body = self._body()
                    self._send(app.store.label_active_learning(
                        int(body["id"]), body["label_sql"]))
                elif self.path == "/api/voice":
                    from ocientai.adapters.voice import make_voice
                    stt, tts = make_voice(app.config)
                    if stt is None:
                        self._send({"error": "voice disabled in config [ai] voice_enabled"}, 400)
                    else:
                        body = self._body()
                        text = stt.transcribe(body.get("text", "").encode(),
                                              body.get("language", "en"))
                        result = app.engine.ask(text, session_id=body.get("session_id", ""))
                        result["spoken"] = tts.synthesise(
                            result["answer"], body.get("language", "en")).decode()
                        self._send(result)
                elif self.path == "/api/saved-questions":
                    body = self._body()
                    self._send(app.store.save_question(
                        body.get("name", body["question"][:60]),
                        body["question"], body.get("sql", "")))
                elif self.path == "/api/osi/import":
                    from ocientai.services.audit import import_osi_yaml
                    body = self._body()
                    self._send(import_osi_yaml(body.get("yaml", "")))
                elif self.path == "/api/feedback":
                    body = self._body()
                    verdict = {"ok": True, "flags": []}
                    if app.config.future_flag("feedback_poisoning_check", True):
                        from ocientai.services import future as future_svc
                        verdict = future_svc.feedback_poisoning_check(
                            app.store, body["question"], int(body["rating"]))
                    if verdict["ok"]:
                        app.store.add_feedback(body["question"], body.get("sql", ""),
                                               int(body["rating"]))
                    self._send({"status": "ok" if verdict["ok"] else "quarantined",
                                **verdict})
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as exc:
                log.exception("request failed: %s %s", self.command, self.path)
                self._send(error_payload(exc), 500)

        def _chat_stream(self, body: dict):
            """Server-Sent Events: status -> result -> done."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(event, payload):
                self.wfile.write(f"event: {event}\n".encode())
                self.wfile.write(b"data: " + json.dumps(
                    payload, default=str).encode() + b"\n\n")
                self.wfile.flush()
            emit("status", {"stage": "thinking"})
            try:
                result = app.chat(body["question"],
                                  session_id=body.get("session_id", ""),
                                  role=body.get("role"))
                emit("result", result)
            except Exception as exc:
                emit("error", error_payload(exc))
            emit("done", {})

        def _export(self, body: dict):
            from ocientai.services.export import EXPORTERS
            columns, rows, fmt = app.export_rows(body)
            exporter, content_type = EXPORTERS.get(fmt, EXPORTERS["csv"])
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition",
                             f'attachment; filename="ocientai-export.{fmt}"')
            self.end_headers()  # no Content-Length: streamed chunk by chunk
            for chunk in exporter(columns, rows):
                self.wfile.write(chunk.encode())
                self.wfile.flush()

        def do_PUT(self):
            if not self._gate():
                return
            try:
                if self.path == "/api/glossary":
                    self._send(app.upsert_term(self._body()))
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as exc:
                log.exception("request failed: %s %s", self.command, self.path)
                self._send(error_payload(exc), 500)

    return Handler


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
