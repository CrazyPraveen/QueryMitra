import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
os.environ["QM_LLM_PROVIDER"] = "mock"

from querymitra.adapters.llm_common import parse_structured
from querymitra.adapters.sqlite_db import SqliteAdapter
from querymitra.api.server import App
from querymitra.config import load_config
from querymitra.domain.catalog import GlossaryTerm
from querymitra.services import guardrails, pipeline, retrieval
from querymitra.services.chat import route_intent
from querymitra.domain.models import Intent
from querymitra.services.eval import run_eval
from querymitra.services.sample import create_sample_db
from querymitra.services.store import Store

ROOT = Path(__file__).parents[1]


def make_app(tmp):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    config = load_config(ROOT / "config" / "app.toml")
    object.__setattr__(config, "store_path", str(Path(tmp) / "store.db"))
    return App(config, db, adapter_name="sqlite")


def test_run_all_pipeline_profiles_and_glossary():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        summary = app.run("all")
        assert summary["tables"] == 5 and summary["glossary_terms"] > 10
        catalog = app.store.load_catalog()
        orders = catalog.table("orders")
        status = orders.column("status")
        assert orders.row_count == 2000
        assert status.distinct_count == 4 and "completed" in status.distinct_values
        assert catalog.table("customers").column("email").pii_tag == "email"
        assert catalog.table("customers").column("email").distinct_values == []  # PII not stored
        assert any(j.left_table == "orders" and j.right_table == "customers"
                   for j in catalog.joins)
        terms = {t.term for t in app.store.load_glossary()}
        assert "customer" in terms and "total total amount" in terms or "order" in terms


def test_glossary_human_edit_wins():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("all")
        app.store.upsert_term(GlossaryTerm(term="revenue", definition="Completed orders only",
                                           maps_to="SUM(orders.total_amount)"))
        app.run("glossary")  # auto regeneration must not overwrite human edit
        revenue = next(t for t in app.store.load_glossary() if t.term == "revenue")
        assert revenue.definition == "Completed orders only" and revenue.source == "human"


def test_chat_intents_and_execution():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("all")
        answer = app.engine.ask("how many customers are there?")
        assert answer["intent"] == "answer" and answer["rows"][0][0] == 200
        sql_only = app.engine.ask("give me SQL for how many orders")
        assert sql_only["intent"] == "sql_only" and sql_only["sql"]
        chart = app.engine.ask("chart orders by status")
        assert chart["intent"] == "chart" and chart["chart"] and chart["rows"]
        meta = app.engine.ask("what tables are there?")
        assert meta["intent"] == "metadata_question" and "orders" in meta["answer"]


def test_guardrails():
    assert guardrails.validate_sql("SELECT * FROM t") == "SELECT * FROM t"
    for bad in ("DROP TABLE t", "SELECT 1; DELETE FROM t", "INSERT INTO t VALUES (1)"):
        try:
            guardrails.validate_sql(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert guardrails.apply_limit("SELECT * FROM t", 10).endswith("LIMIT 10")
    assert guardrails.apply_limit("SELECT * FROM t LIMIT 5", 10).endswith("LIMIT 5")


def test_structured_output_parsing_and_intent_router():
    result = parse_structured('{"intent":"answer","sql":"SELECT 1","explanation":"x",'
                              '"assumptions":[],"chart":null,"confidence":0.9}')
    assert result.sql == "SELECT 1"
    assert route_intent("give me SQL for revenue") is Intent.SQL_ONLY
    assert route_intent("show trend of orders") is Intent.CHART
    assert route_intent("how many users?") is Intent.ANSWER


def test_retrieval_schema_linking_and_value_grounding():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("all")
        catalog = app.store.load_catalog()
        tables = retrieval.link_schema("revenue from Chennai customers", catalog,
                                       app.store.load_glossary())
        names = {t.name for t in tables}
        assert "customers" in names
        grounded = retrieval.ground_values("customers in Chennai", tables)
        assert any(g["value"] == "Chennai" for g in grounded)


def test_feedback_becomes_example_and_eval_runs():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("all")
        app.store.add_feedback("how many customers are there?",
                               "SELECT COUNT(*) FROM customers", 1)
        assert any("customers" in e["sql"] for e in app.store.examples())
        report = run_eval(app)
        assert report["total"] == 11 and report["execution_accuracy"] >= 0.9


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
    print("all core tests passed")
