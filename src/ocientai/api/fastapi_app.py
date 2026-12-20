"""Optional FastAPI layer (pip install ocientai[api]); same App core."""
from typing import Any

from ocientai.api.server import App
from ocientai.config import load_config
from ocientai.core.logging_setup import get_logger

log = get_logger('fastapi_app')


def _audit(core: App, client: str, request: Any, status: int) -> None:
    if not core.config.audit_log:
        return
    try:
        core.store.add_audit(
            client, f"{request.method} {request.url.path}", status)
    except Exception as exc:
        log.warning("audit log failed: %s", exc)


def _register_middleware(api: Any, core: App) -> None:
    """Auth + rate limit + audit gate for /api/* (health stays public)."""
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from ocientai.services import security
    limiter = security.RateLimiter(core.config.rate_limit_per_minute)

    @api.middleware("http")
    async def gate(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/api/") and request.url.path not in (
                "/api/health", "/api/ready"):
            client = request.client.host if request.client else "?"
            if not security.check_api_key(core.config.api_key,
                                          security.extract_api_key(request.headers)):
                _audit(core, client, request, 401)
                log.warning("unauthorized request: %s %s", request.method,
                            request.url.path)
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            if not limiter.allow(client):
                _audit(core, client, request, 429)
                log.warning("rate limit exceeded: %s %s", request.method,
                            request.url.path)
                return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
            _audit(core, client, request, 200)
        return await call_next(request)


def _register_read_routes(api: Any, core: App) -> None:
    @api.get("/api/health")
    def health() -> dict:
        return core.health()

    @api.get("/api/ready")
    def ready() -> Any:
        from fastapi.responses import JSONResponse
        result = core.readiness()
        return JSONResponse(result,
                            status_code=200 if result["ready"] else 503)

    @api.get("/metrics")
    def metrics() -> Any:
        from fastapi.responses import PlainTextResponse
        from ocientai.services.automation import prometheus_metrics
        return PlainTextResponse(
            prometheus_metrics(core.store, core.adapter.name),
            media_type="text/plain; version=0.0.4")

    @api.get("/api/history/candidates")
    def history_candidates() -> Any:
        return core.store.history_candidates()

    @api.get("/api/history")
    def history() -> Any:
        return core.store.history()

    @api.get("/api/question-analytics")
    def question_analytics() -> Any:
        return core.store.question_analytics()

    @api.get("/api/suggestions")
    def suggestions() -> dict:
        return core.suggestions()

    @api.get("/api/preflight")
    def preflight() -> dict:
        return core.preflight()

    @api.get("/api/catalog")
    def catalog() -> dict:
        return core.catalog()

    @api.get("/api/glossary")
    def glossary() -> list[dict]:
        return core.glossary()

    @api.get("/api/metrics")
    def metrics_list() -> list[dict]:
        return core.store.load_metrics()


def _register_write_routes(api: Any, core: App) -> None:
    from pydantic import BaseModel

    class ChatRequest(BaseModel):
        question: str
        session_id: str = ""
        role: str | None = None
        page: int | None = None
        page_size: int | None = None

    class FeedbackRequest(BaseModel):
        question: str
        sql: str = ""
        rating: int

    @api.post("/api/run/{kind}")
    def run(kind: str) -> dict:
        return core.run(kind)

    @api.post("/api/refresh/{scope}/{table}")
    def refresh_table(scope: str, table: str) -> dict:
        return core.refresh(scope, table)

    @api.post("/api/refresh/{scope}/{table}/{column}")
    def refresh_column(scope: str, table: str, column: str) -> dict:
        return core.refresh(scope, table, column)

    @api.post("/api/history/mine")
    def mine_history() -> dict:
        return core.mine_history()

    @api.post("/api/history/candidates/{candidate_id}/{action}")
    def decide_history(candidate_id: int, action: str) -> Any:
        return core.store.decide_history_candidate(
            candidate_id, approve=action == "approve")

    @api.post("/api/chat")
    def chat(request: ChatRequest) -> dict:
        return core.chat(request.question,
                         session_id=request.session_id, role=request.role,
                         page=request.page, page_size=request.page_size)

    @api.post("/api/feedback")
    def feedback(request: FeedbackRequest) -> dict:
        core.store.add_feedback(request.question, request.sql, request.rating)
        return {"status": "ok"}

    @api.put("/api/glossary")
    def upsert_glossary(payload: dict) -> Any:
        from fastapi.responses import JSONResponse
        try:
            return core.upsert_term(payload)
        except ValueError as exc:
            return JSONResponse({"error": str(exc),
                                 "code": "validation_error"}, status_code=400)

    @api.put("/api/metrics")
    def upsert_metric(payload: dict) -> Any:
        from fastapi.responses import JSONResponse
        try:
            return core.upsert_metric(payload)
        except ValueError as exc:
            return JSONResponse({"error": str(exc),
                                 "code": "validation_error"}, status_code=400)


def _register_exception_handlers(api: Any) -> None:
    """Every failure is one complete JSON body with the right status:
    validation 400, startup/budget statuses preserved, never HTML 500."""
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from ocientai.core.util import error_payload

    @api.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError) -> Any:
        return JSONResponse({"error": str(exc),
                             "code": "validation_error"}, status_code=400)

    @api.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> Any:
        status = int(getattr(exc, "status", 0) or 0) or 500
        if status >= 500:
            log.exception("request failed: %s %s",
                          request.method, request.url.path)
        payload = error_payload(exc)
        if getattr(exc, "code", None):
            payload["code"] = exc.code
        return JSONResponse(payload, status_code=status)


def create_app(db_path: str = "data/sample.db",
               config_path: str = "config/app.toml") -> Any:
    from fastapi import FastAPI

    core = App(load_config(config_path), db_path)
    api = FastAPI(title="OcientAI")
    try:
        from fastapi.middleware.gzip import GZipMiddleware
        api.add_middleware(GZipMiddleware, minimum_size=1024)
    except Exception:
        pass
    _register_exception_handlers(api)
    _register_middleware(api, core)
    # Route paths/methods/names unchanged from the original layout.
    _register_read_routes(api, core)
    _register_write_routes(api, core)
    # Same startup repair as the stdlib server: build missing
    # metadata/profiling/glossary/examples in the background, gate
    # readiness/chat until done.
    core.ensure_startup(background=True)
    return api
