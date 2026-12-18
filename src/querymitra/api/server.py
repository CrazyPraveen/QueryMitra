"""HTTP API (stdlib) + static frontend. FastAPI variant in fastapi_app.py."""
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from querymitra.adapters.embeddings import make_embedder
from querymitra.adapters.factory import make_db_adapter
from querymitra.adapters.http_llm import make_llm_provider
from querymitra.config import AppConfig
from querymitra.domain.catalog import GlossaryTerm
from querymitra.services import pipeline
from querymitra.services.chat import ChatEngine
from querymitra.services import drift as drift_svc
from querymitra.services import router as router_svc
from querymitra.services import security
from querymitra.services.store import Store
from querymitra.core.logging_setup import get_logger
from querymitra.core.util import error_payload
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
        self.engine = ChatEngine(self.adapter, self.store,
                                 make_llm_provider(config.llm), config,
                                 embedder=make_embedder(config),
                                 escalation_llm=router_svc.make_escalation_llm(config))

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
        from querymitra.services.history_mining import mine_history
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
            if not self.path.startswith("/api/") or self.path == "/api/health":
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
            try:
                if self.path in ("/", "/index.html"):
                    self._send(STATIC.read_bytes(), content_type="text/html")
                elif self.path == "/api/health":
                    self._send({"status": "ok", "adapter": app.adapter.name,
                                "llm_provider": app.config.llm.provider,
                                "llm_model": app.config.llm.model})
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
                    from querymitra.services.audit import report_digest
                    self._send(report_digest(app.store, app.config))
                elif self.path == "/api/glossary/conflicts":
                    from querymitra.services.audit import synonym_conflicts
                    self._send(synonym_conflicts(app.store.load_glossary(),
                                                 app.store.load_metrics()))
                elif self.path == "/api/osi":
                    from querymitra.services.audit import export_osi_yaml
                    self._send(export_osi_yaml(app.store.load_catalog(),
                                               app.store.load_glossary(),
                                               app.store.load_metrics()).encode(),
                               content_type="text/yaml")
                elif self.path == "/api/alerts":
                    self._send(app.store.alerts())
                elif self.path.startswith("/api/canary"):
                    from querymitra.services import future as future_svc
                    session = self.path.split("session=")[-1] if "session=" in self.path else ""
                    self._send(future_svc.canary_resolve(app.config, session))
                elif self.path == "/api/eval-report":
                    from querymitra.services.eval import regression_report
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
                    self._send(app.engine.ask(body["question"],
                                              session_id=body.get("session_id", ""),
                                              role=body.get("role")))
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
                    from querymitra.services.watcher import check_anomalies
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
                    from querymitra.adapters.voice import make_voice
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
                    from querymitra.services.audit import import_osi_yaml
                    body = self._body()
                    self._send(import_osi_yaml(body.get("yaml", "")))
                elif self.path == "/api/feedback":
                    body = self._body()
                    verdict = {"ok": True, "flags": []}
                    if app.config.future_flag("feedback_poisoning_check", True):
                        from querymitra.services import future as future_svc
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
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"QueryMitra on http://{host}:{port} (adapter={app.adapter.name}, "
          f"llm={config.llm.provider}/{config.llm.model})")
    server.serve_forever()
