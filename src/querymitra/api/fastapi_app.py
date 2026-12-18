"""Optional FastAPI layer (pip install querymitra[api]); same App core."""
from querymitra.api.server import App
from querymitra.config import load_config


def create_app(db_path: str = "data/sample.db", config_path: str = "config/app.toml"):
    from fastapi import FastAPI
    from pydantic import BaseModel

    core = App(load_config(config_path), db_path)
    api = FastAPI(title="QueryMitra")

    class ChatRequest(BaseModel):
        question: str

    class FeedbackRequest(BaseModel):
        question: str
        sql: str = ""
        rating: int

    @api.get("/api/health")
    def health():
        return {"status": "ok", "adapter": core.adapter.name}

    @api.post("/api/run/{kind}")
    def run(kind: str):
        return core.run(kind)

    @api.post("/api/chat")
    def chat(request: ChatRequest):
        return core.engine.ask(request.question)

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
