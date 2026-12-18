"""Tests for the 14 v1.1 AI enhancement layers."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
os.environ["QM_LLM_PROVIDER"] = "mock"

from querymitra.adapters.federation import FederatedAdapter
from querymitra.adapters.vector_store import make_vector_store
from querymitra.adapters.voice import make_voice
from querymitra.api.server import App
from querymitra.config import load_config
from querymitra.services import critic, drift, entity_link, insights, planner, router
from querymitra.services.eval import grow_golden, regression_report, run_eval
from querymitra.services.metrics import match_metrics, seed_metrics
from querymitra.services.sample import create_sample_db

ROOT = Path(__file__).parents[1]


def make_app(tmp):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    config = load_config(ROOT / "config" / "app.toml")
    object.__setattr__(config, "store_path", str(Path(tmp) / "store.db"))
    app = App(config, db, adapter_name="sqlite")
    app.run("all")
    return app, db


def test_planner_and_followup():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        catalog = app.store.load_catalog()
        plan = planner.plan_question("compare revenue growth by month",
                                     catalog.tables)
        assert plan["complex"] and any("CTE" in s for s in plan["steps"])
        q, is_fu = planner.resolve_followup(
            "only Chennai", [{"question": "revenue by city"}])
        assert is_fu and "Chennai" in q and "revenue by city" in q


def test_critic_and_privacy():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        catalog = app.store.load_catalog()
        bad = critic.verify_sql("SELECT * FROM nope_table", "x", catalog)
        assert not bad["ok"] and "unknown table" in bad["issues"][0]
        warn = critic.verify_sql("SELECT * FROM orders", "x", catalog)
        assert any("SELECT *" in w for w in warn["warnings"])
        rows, masked = critic.mask_rows(
            ["name", "email"], [["Asha", "asha@example.com"]], "analyst", catalog)
        assert masked and rows[0][1] != "asha@example.com"
        rows2, masked2 = critic.mask_rows(["email"], [["a@b.com"]], "admin", catalog)
        assert not masked2 and rows2[0][0] == "a@b.com"
        assert "Blocked by guardrails" in critic.explain_block("DROP not allowed")


def test_metrics_layer():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        metrics = app.store.load_metrics()
        assert any(m["name"] == "revenue" for m in metrics)
        assert match_metrics("total revenue by city", metrics)
        app.store.upsert_metric({"name": "revenue", "expression": "SUM(x)",
                                 "definition": "human", "synonyms": [],
                                 "table": "orders"})
        app.run("glossary")  # auto seeding must not overwrite human metric
        rev = next(m for m in app.store.load_metrics() if m["name"] == "revenue")
        assert rev["definition"] == "human"
        out = app.engine.ask("total revenue by status")
        assert "revenue" in out["metrics"]


def test_entity_linking_and_multilingual():
    normalised, lang = entity_link.normalise_question(
        "evvalavu vaadikkaiyaalar irukaanga")
    assert "how many" in normalised and "customer" in normalised
    assert lang == "tanglish"
    tamil, lang2 = entity_link.normalise_question("எத்தனை வாடிக்கையாளர்கள்")
    assert lang2 == "ta" and "how many" in tamil
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        catalog = app.store.load_catalog()
        hits = entity_link.link_entities("customers in Chenai",  # typo
                                         catalog.tables, app.store.load_glossary())
        assert any(h["value"] == "Chennai" and h["match"] in ("fuzzy", "phonetic")
                   for h in hits)


def test_insights_and_chart_recommender():
    rows = [["web", 900], ["mobile", 100], ["store", 50], ["partner", 10]]
    n = insights.narrate(["channel", "orders"], rows)
    assert n["insights"] and "web" in n["insights"][0] and n["followups"]
    assert insights.recommend_chart(["month", "revenue"], rows, "chart")["chart_type"] == "line"
    assert insights.recommend_chart(["channel", "orders"], rows, "chart",
                                    "share by channel")["chart_type"] == "pie"
    assert insights.recommend_chart(["channel", "orders"], rows, "answer") is None


def test_chat_memory_cache_active_learning():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        first = app.engine.ask("orders by status", session_id="s1")
        assert first["insights"] is not None and first["plan"]
        second = app.engine.ask("orders by status", session_id="s1")
        assert second.get("cached") is True
        follow = app.engine.ask("only completed", session_id="s1")
        assert follow["followup"] is True
        assert app.store.conversation("s1")
        # low-confidence path queues for labelling; label becomes example
        item = app.store.queue_active_learning("q?", "SELECT 1", 0.3, "low")
        labelled = app.store.label_active_learning(item, "SELECT COUNT(*) FROM orders")
        assert labelled["status"] == "labelled"
        assert any(e["question"] == "q?" for e in app.store.examples())


def test_drift_watcher():
    with tempfile.TemporaryDirectory() as tmp:
        app, db = make_app(tmp)
        clean = drift.check_drift(app.adapter, app.store, app.config)
        assert clean["drift"]["changed"] is False
        import sqlite3
        conn = sqlite3.connect(db)
        conn.execute("ALTER TABLE customers ADD COLUMN loyalty_tier TEXT")
        conn.commit(); conn.close()
        changed = drift.check_drift(app.adapter, app.store, app.config)
        assert changed["drift"]["changed"] and changed["updated"]
        assert "customers.loyalty_tier" in changed["drift"]["added_columns"]
        assert app.store.load_catalog().table("customers").column("loyalty_tier")


def test_router_cache_and_vector_store():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        assert router.cache_key(" Q ", "sqlite", "analyst") == \
            router.cache_key("q", "sqlite", "analyst")
        assert router.should_escalate(0.1, True, app.config) is False  # no model set
        object.__setattr__(app.config, "ai",
                           {**app.config.ai, "escalation_model": "qwen2.5-coder:7b"})
        assert router.should_escalate(0.1, True, app.config) is True
        assert router.should_escalate(0.99, True, app.config) is False
        vs = make_vector_store(app.config)
        vs.upsert([{"id": "1", "text": "orders revenue channel", "metadata": {}},
                   {"id": "2", "text": "customers city segment", "metadata": {}}])
        hits = vs.search("revenue by channel")
        assert hits and hits[0]["id"] == "1"


def test_voice_and_federation():
    with tempfile.TemporaryDirectory() as tmp:
        app, db = make_app(tmp)
        assert make_voice(app.config) == (None, None)  # disabled by default
        object.__setattr__(app.config, "ai",
                           {**app.config.ai, "voice_enabled": True})
        stt, tts = make_voice(app.config)
        assert stt.transcribe(b"how many orders") == "how many orders"
        assert b"answer" in tts.synthesise("answer")
        db2 = create_sample_db(str(Path(tmp) / "second.db"))
        fed = FederatedAdapter({"a": db, "b": db2})
        cols, rows = fed.execute_readonly(
            "SELECT (SELECT COUNT(*) FROM a.customers) + "
            "(SELECT COUNT(*) FROM b.customers) AS total")
        assert rows[0][0] == 400
        catalog = fed.fetch_catalog()
        assert {t.schema for t in catalog.tables} == {"a", "b"}
        try:
            fed.execute_readonly("DROP TABLE a.customers")
            raise AssertionError("write allowed")
        except ValueError:
            pass


def test_eval_expansion_and_regression():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        app.store.add_feedback("orders by channel please",
                               "SELECT channel, COUNT(*) FROM orders GROUP BY channel", 1)
        golden = grow_golden(app.store)
        assert len(golden) > 11
        report = run_eval(app, golden)
        assert report["total"] == len(golden)
        run_eval(app, golden)
        regression = regression_report(app.store)
        assert regression["total_runs"] >= 2 and regression["models"]




def test_tokenizer_and_context_budget():
    from querymitra.services.tokens import TokenBudget, Tokenizer
    tok = Tokenizer()
    assert tok.count("") == 0 and tok.count("hello world") >= 2
    assert tok.count("x" * 400) >= 100
    assert tok.count(tok.truncate("line\n" * 200, 20)) <= 20
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        object.__setattr__(app.config, "ai",
                           {**app.config.ai, "context_window": 512,
                            "reserved_output_tokens": 128})
        budget = TokenBudget(app.config)
        prompt, report = budget.assemble({
            "schema": "TABLE orders (id INT)\n" * 100,
            "examples": "EXAMPLE Q: x\nEXAMPLE SQL: SELECT 1\n" * 50,
            "question": "QUESTION: how many orders?"})
        assert report["within_budget"] and report["input_tokens"] <= 384
        assert "how many orders" in prompt  # question never dropped
        assert report["truncated"]
        out = app.engine.ask("how many customers are there?")
        assert out["token_usage"]["input_tokens"] > 0
        assert out["token_usage"]["context_window"] == 512


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
    print("all enhancement tests passed")