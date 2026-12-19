"""HTTP API (stdlib) + static frontend. FastAPI variant in fastapi_app.py."""
import json
import threading
from collections.abc import Callable
from typing import Any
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

    def chat(self, question: str, session_id: str = "", role: str | None = None,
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

    def suggestions(self, limit: int = 8) -> dict:
        from ocientai.services.suggestions import build_suggestions
        return build_suggestions(self.store, limit)

    def preflight(self) -> dict:
        from ocientai.services.preflight import run_preflight
        return run_preflight(self.adapter, self.store, self.config)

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
                         "Content-Type, X-API-Key, Authorization")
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

    def _gate(self) -> bool:
        """Auth + rate limit + audit for /api/* (health stays public)."""
        path = urlparse(self.path).path
        if path in ("/api/health", "/api/ready", "/metrics") or \
                not path.startswith("/api/"):
            return True
        client = self.client_address[0]
        status = 200
        if not security.check_api_key(self.app.config.api_key,
                                      security.extract_api_key(self.headers)):
            status = 401
        elif not self.limiter.allow(client):
            status = 429
        if self.app.config.audit_log:  # audit BEFORE responding (no race)
            self.app.store.add_audit(client, f"{self.command} {self.path}", status)
        if status == 401:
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
        ready = self.app.readiness()
        self._send(ready, 200 if ready["ready"] else 503)

    def _get_metrics_text(self) -> None:
        from ocientai.services.automation import prometheus_metrics
        self._send(prometheus_metrics(self.app.store, self.app.adapter.name).encode(),
                   content_type="text/plain; version=0.0.4")

    def _get_digest(self) -> None:
        from ocientai.services.audit import report_digest
        self._send(report_digest(self.app.store, self.app.config))

    def _get_glossary_conflicts(self) -> None:
        from ocientai.services.audit import synonym_conflicts
        self._send(synonym_conflicts(self.app.store.load_glossary(),
                                     self.app.store.load_metrics()))

    def _get_osi(self) -> None:
        from ocientai.services.audit import export_osi_yaml
        self._send(export_osi_yaml(self.app.store.load_catalog(),
                                   self.app.store.load_glossary(),
                                   self.app.store.load_metrics()).encode(),
                   content_type="text/yaml")

    def _get_canary(self) -> None:
        from ocientai.services import future as future_svc
        session = self.path.split("session=")[-1] if "session=" in self.path else ""
        self._send(future_svc.canary_resolve(self.app.config, session))

    def _get_eval_report(self) -> None:
        from ocientai.services.eval import regression_report
        self._send(regression_report(self.app.store))

    def _get_routes(self) -> dict[str, Callable[[], None]]:
        send = self._send
        return {
            "/": self._get_index,
            "/index.html": self._get_index,
            "/api/health": lambda: send(self.app.health()),
            "/api/ready": self._get_ready,
            "/metrics": self._get_metrics_text,
            "/api/catalog": lambda: send(self.app.catalog()),
            "/api/suggestions": lambda: send(self.app.suggestions()),
            "/api/preflight": lambda: send(self.app.preflight()),
            "/api/glossary": lambda: send(self.app.glossary()),
            "/api/audit": lambda: send(self.app.store.audit()),
            "/api/history": lambda: send(self.app.store.history()),
            "/api/question-analytics": lambda: send(self.app.store.question_analytics()),
            "/api/metrics": lambda: send(self.app.store.load_metrics()),
            "/api/active-learning": lambda: send(self.app.store.active_learning_queue()),
            "/api/history/candidates": lambda: send(self.app.store.history_candidates()),
            "/api/saved-questions": lambda: send(self.app.store.saved_questions()),
            "/api/digest": self._get_digest,
            "/api/glossary/conflicts": self._get_glossary_conflicts,
            "/api/osi": self._get_osi,
            "/api/alerts": lambda: send(self.app.store.alerts()),
            "/api/eval-report": self._get_eval_report,
        }

    # --- POST handlers ---
    def _post_run(self) -> None:
        self._send(self.app.run(self.path.rsplit("/", 1)[-1]))

    def _post_chat(self) -> None:
        body = self._body()
        self._send(self.app.chat(body["question"],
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
        self._send(self.app.refresh(scope, table, column))

    def _post_history_candidate(self) -> None:
        parts = [p for p in self.path.split("/") if p]
        candidate_id, action = int(parts[3]), parts[4]
        if action not in ("approve", "reject"):
            raise ValueError(f"unknown action: {action}")
        self._send(self.app.store.decide_history_candidate(
            candidate_id, approve=action == "approve"))

    def _post_anomaly_check(self) -> None:
        from ocientai.services.watcher import check_anomalies
        body = self._body() if int(self.headers.get("Content-Length") or 0) else {}
        self._send(check_anomalies(self.app.adapter, self.app.store, self.app.config,
                                   update_baseline=bool(body.get("update_baseline"))))

    def _post_drift(self) -> None:
        self._send(drift_svc.check_drift(self.app.adapter, self.app.store, self.app.config))

    def _post_active_learning_label(self) -> None:
        body = self._body()
        self._send(self.app.store.label_active_learning(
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
            result = self.app.engine.ask(text, session_id=body.get("session_id", ""))
            result["spoken"] = tts.synthesise(
                result["answer"], body.get("language", "en")).decode()
            self._send(result)

    def _post_saved_question(self) -> None:
        body = self._body()
        self._send(self.app.store.save_question(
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
                self.app.store, body["question"], int(body["rating"]))
        if verdict["ok"]:
            self.app.store.add_feedback(body["question"], body.get("sql", ""),
                                   int(body["rating"]))
        self._send({"status": "ok" if verdict["ok"] else "quarantined",
                    **verdict})

    def _post_routes(self) -> dict[str, Callable[[], None]]:
        return {
            "/api/chat": self._post_chat,
            "/api/chat/stream": lambda: self._chat_stream(self._body()),
            "/api/export": lambda: self._export(self._body()),
            "/api/history/mine": lambda: self._send(self.app.mine_history()),
            "/api/anomaly-check": self._post_anomaly_check,
            "/api/drift": self._post_drift,
            "/api/active-learning/label": self._post_active_learning_label,
            "/api/voice": self._post_voice,
            "/api/saved-questions": self._post_saved_question,
            "/api/osi/import": self._post_osi_import,
            "/api/feedback": self._post_feedback,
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
            self._send(error_payload(exc), 500)

    def do_POST(self) -> None:
        if not self._gate():
            return
        try:
            self._dispatch(self._post_routes(), (
                ("/api/run/", self._post_run),
                ("/api/refresh/", self._post_refresh),
                ("/api/history/candidates/", self._post_history_candidate),
            ))
        except Exception as exc:
            log.exception("request failed: %s %s", self.command, self.path)
            self._send(error_payload(exc), 500)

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
            result = self.app.chat(body["question"],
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
        columns, rows, fmt = self.app.export_rows(body)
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
                {"/api/glossary": lambda: self._send(self.app.upsert_term(self._body()))},
                ())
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
