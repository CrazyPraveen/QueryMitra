"""Scope guard, question log, live/cache, huge-table guards, selftest wiring."""
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
os.environ["QM_LLM_PROVIDER"] = "mock"

from querymitra.adapters.mock_llm import MockLlmProvider
from querymitra.adapters.sqlite_db import SqliteAdapter
from querymitra.config import load_config
from querymitra.domain.catalog import Catalog, Column, Table
from querymitra.services import guardrails, pipeline, scope as scope_svc
from querymitra.services.chat import ChatEngine
from querymitra.services.sample import create_sample_db
from querymitra.services.store import Store

ROOT = Path(__file__).parents[1]


def make_engine(tmp):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    config = replace(load_config(ROOT / "config" / "app.toml"),
                     store_path=str(Path(tmp) / "store.db"))
    store = Store(config.store_path)
    adapter = SqliteAdapter(db)
    pipeline.run_all(adapter, store, config)
    return ChatEngine(adapter, store, MockLlmProvider(), config), store, config, adapter


class ExplodingAdapter:
    """Fails the test if any DB query is executed."""
    name = "sqlite"
    dialect = "sqlite"

    def execute_readonly(self, *a, **k):
        raise AssertionError("DB must not be queried for out-of-scope questions")


class ExplodingLlm:
    def generate_sql(self, *a, **k):
        raise AssertionError("LLM must not be called for out-of-scope questions")


def test_scope_classification():
    with tempfile.TemporaryDirectory() as tmp:
        engine, store, config, _ = make_engine(tmp)
        catalog, glossary = store.load_catalog(), store.load_glossary()
        metrics = store.load_metrics()
        cases = {"hi": "greeting", "hello!": "greeting", "thanks": "greeting",
                 "what is the weather today?": "out_of_scope",
                 "who won the cricket match?": "out_of_scope",
                 "capital of France?": "out_of_scope",
                 "write a python program to sort a list": "out_of_scope",
                 "show me data": "ambiguous",
                 "how many customers are there?": "in_scope",
                 "total revenue by status": "in_scope",
                 "chart orders by channel": "in_scope"}
        for question, expected in cases.items():
            got = scope_svc.classify(question, catalog, glossary, metrics)
            assert got["scope"] == expected, (question, got)


def test_out_of_scope_never_touches_db_or_llm():
    with tempfile.TemporaryDirectory() as tmp:
        engine, store, config, _ = make_engine(tmp)
        engine.adapter, engine.llm = ExplodingAdapter(), ExplodingLlm()
        for q in ("hi", "weather in Chennai today?", "tell me a joke"):
            out = engine.ask(q)
            assert out["sql"] is None and out["rows"] == [], out
            assert out["scope"] in ("greeting", "out_of_scope"), out
            assert "customers" in out["answer"] or "orders" in out["answer"], out
        log = store.history()
        assert len(log) >= 3
        assert {r["scope"] for r in log} <= {"greeting", "out_of_scope"}
        assert all(r["latency_ms"] is not None for r in log)


def test_question_log_utilisation_and_analytics():
    with tempfile.TemporaryDirectory() as tmp:
        engine, store, config, _ = make_engine(tmp)
        out = engine.ask("how many customers are there?")
        assert out["scope"] == "in_scope" and out["live"] is True, out
        engine.ask("how many customers are there?")  # cache hit, still logged
        engine.ask("what is the weather?")
        analytics = store.question_analytics()
        assert analytics["total"] >= 3, analytics
        assert analytics["by_scope"].get("out_of_scope") == 1, analytics
        assert analytics["recent_unanswered"], analytics
        similar = store.similar_questions("how many customers do we have?")
        assert similar and "customers" in similar[0]["question"], similar
        store.add_feedback("how many customers are there?", out["sql"], 1)
        assert store.history()[0]["feedback"] is not None or \
            any(r["feedback"] == 1 for r in store.history())


def test_cache_invalidated_by_catalog_refresh():
    with tempfile.TemporaryDirectory() as tmp:
        engine, store, config, adapter = make_engine(tmp)
        first = engine.ask("how many customers are there?")
        second = engine.ask("how many customers are there?")
        assert second.get("cached") is True, second
        version = store.catalog_version()
        pipeline.refresh_table(adapter, store, config, "customers")
        assert store.catalog_version() > version
        third = engine.ask("how many customers are there?")
        assert not third.get("cached") and third["live"] is True, third


def huge_catalog():
    orders = Table(name="orders", row_count=100_000_000, time_key="order_ts",
                   clustering_key=["customer_id"],
                   columns=[Column("id", "INT", is_primary_key=True),
                            Column("customer_id", "INT"),
                            Column("order_ts", "TIMESTAMP"),
                            Column("amount", "DECIMAL")],
                   indexes=[{"name": "idx_cust", "columns": ["customer_id"]}])
    return Catalog(database="x", adapter="ocient", tables=[orders])


def test_huge_table_guards():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, config, _ = make_engine(tmp)
        catalog = huge_catalog()
        star = guardrails.huge_table_guard("SELECT * FROM orders LIMIT 10",
                                           catalog, config)
        assert not star["ok"] and "SELECT *" in star["issues"][0]
        no_filter = guardrails.huge_table_guard(
            "SELECT COUNT(*) FROM orders", catalog, config)
        assert not no_filter["ok"] and "order_ts" in no_filter["issues"][0]
        ok = guardrails.huge_table_guard(
            "SELECT customer_id, SUM(amount) FROM orders "
            "WHERE order_ts >= '2026-01-01' GROUP BY customer_id", catalog, config)
        assert ok["ok"], ok
        small = Catalog(tables=[Table(name="orders", row_count=10,
                                      columns=[Column("id")])])
        assert guardrails.huge_table_guard("SELECT * FROM orders", small,
                                           config)["ok"]


def test_explain_cost_gate():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, config, _ = make_engine(tmp)

        class FakeAdapter:
            def explain(self, sql):
                return "Seq Scan rows=90000000 cost=1"

        gate = guardrails.explain_gate(FakeAdapter(), "SELECT 1", config)
        assert not gate["ok"] and gate["estimated_rows"] == 90_000_000
        assert guardrails.explain_gate(object(), "SELECT 1", config)["ok"]


def test_sampled_profiling_labels_approx():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        adapter = SqliteAdapter(db)
        profile = adapter.profile_table("orders", sample_rows=50)
        assert profile["sampled"] is True and profile["sample_size"] == 50
        assert profile["row_count"] > 50
        col = profile["columns"]["status"]
        assert col["distinct_approx"] is True
        assert len(col["distinct_values"]) <= 500
        full = adapter.profile_table("orders", sample_rows=100000)
        assert full["sampled"] is False
        assert full["columns"]["status"]["distinct_approx"] is False


def test_selftest_wiring_and_docs():
    assert (ROOT / "TESTING.md").exists()
    assert "selftest" in (ROOT / "Makefile").read_text()
    from querymitra.services.selftest import run_selftest
    assert callable(run_selftest)


if __name__ == "__main__":
    test_scope_classification()
    test_out_of_scope_never_touches_db_or_llm()
    test_question_log_utilisation_and_analytics()
    test_cache_invalidated_by_catalog_refresh()
    test_huge_table_guards()
    test_explain_cost_gate()
    test_sampled_profiling_labels_approx()
    test_selftest_wiring_and_docs()
    print("scope/guard tests passed")
