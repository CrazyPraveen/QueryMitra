"""Optional FastAPI layer (pip install ocientai[api]); same App core."""
from ocientai.api.server import App
from ocientai.config import load_config


def create_app(db_path: str = "data/sample.db", config_path: str = "config/app.toml"):
    from fastapi import FastAPI
    from pydantic import BaseModel

    core = App(load_config(config_path), db_path)
    api = FastAPI(title="OcientAI")

    from fastapi import Request
    from fastapi.responses import JSONResponse

    from ocientai.services import security
    limiter = security.RateLimiter(core.config.rate_limit_per_minute)

    @api.middleware("http")
    async def gate(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            client = request.client.host if request.client else "?"
            if not security.check_api_key(core.config.api_key,
                                          security.extract_api_key(request.headers)):
                if core.config.audit_log:
                    core.store.add_audit(client, f"{request.method} {request.url.path}", 401)
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            if not limiter.allow(client):
                if core.config.audit_log:
                    core.store.add_audit(client, f"{request.method} {request.url.path}", 429)
                return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
            if core.config.audit_log:
                core.store.add_audit(client, f"{request.method} {request.url.path}", 200)
        return await call_next(request)

    class ChatRequest(BaseModel):
        question: str

    class FeedbackRequest(BaseModel):
        question: str
        sql: str = ""
        rating: int

    @api.get("/api/health")
    def health():
        return core.health()

    @api.get("/api/ready")
    def ready():
        return core.readiness()

    @api.get("/metrics")
    def metrics():
        from fastapi.responses import PlainTextResponse
        from ocientai.services.automation import prometheus_metrics
        return PlainTextResponse(
            prometheus_metrics(core.store, core.adapter.name),
            media_type="text/plain; version=0.0.4")

    @api.post("/api/run/{kind}")
    def run(kind: str):
        return core.run(kind)

    @api.post("/api/refresh/{scope}/{table}")
    def refresh_table(scope: str, table: str):
        return core.refresh(scope, table)

    @api.post("/api/refresh/{scope}/{table}/{column}")
    def refresh_column(scope: str, table: str, column: str):
        return core.refresh(scope, table, column)

    @api.post("/api/history/mine")
    def mine_history():
        return core.mine_history()

    @api.get("/api/history/candidates")
    def history_candidates():
        return core.store.history_candidates()

    @api.post("/api/history/candidates/{candidate_id}/{action}")
    def decide_history(candidate_id: int, action: str):
        return core.store.decide_history_candidate(
            candidate_id, approve=action == "approve")

    @api.post("/api/chat")
    def chat(request: ChatRequest):
        return core.chat(request.question)

    @api.get("/api/history")
    def history():
        return core.store.history()

    @api.get("/api/question-analytics")
    def question_analytics():
        return core.store.question_analytics()

    @api.get("/api/catalog")
    def catalog():
        return core.catalog()

    @api.get("/api/glossary")
    def glossary():
        return core.glossary()

    @api.post("/api/feedback")
    def feedback(request: FeedbackRequest):
        core.store.add_feedback(request.question, request.sql, request.rating)
        return {"status": "ok"}

    return api
