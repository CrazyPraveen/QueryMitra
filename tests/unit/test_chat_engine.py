import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.domain.models import Intent, SqlResult
from ocientai.services.chat import ChatEngine, route_intent


def test_route_intent_patterns():
    assert route_intent("give me SQL for top customers") is Intent.SQL_ONLY
    assert route_intent("write a query to count orders") is Intent.SQL_ONLY
    assert route_intent("chart revenue by month") is Intent.CHART
    assert route_intent("revenue trend over time") is Intent.CHART
    assert route_intent("explain what revenue means") is Intent.EXPLAIN
    assert route_intent("what tables do you have?") is Intent.METADATA
    assert route_intent("compare app vs web") is Intent.COMPARE
    assert route_intent("list top 5 customers") is Intent.TABLE
    assert route_intent("how many customers?") is Intent.ANSWER


def test_ask_before_run_all_clarifies():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)  # no run-all
        out = app.engine.ask("how many customers are there?")
        assert out["intent"] == "clarify" and out["sql"] is None
        assert "Run All" in out["answer"]


def test_ask_greeting_and_out_of_scope_never_execute():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        for question, scope in (("hello", "greeting"),
                                ("what is the weather today?", "out_of_scope"),
                                ("show me data", "ambiguous")):
            out = app.engine.ask(question)
            assert out["scope"] == scope, (question, out)
            assert out["sql"] is None and out["rows"] == []
            assert out["live"] is False
        outcomes = {h["outcome"] for h in app.store.history()}
        assert {"greeting", "out_of_scope"} <= outcomes


def test_ask_metadata_question():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("what tables do you have?")
        assert out["intent"] == "metadata_question"
        assert "orders" in out["answer"] and out["sql"] is None


def test_ask_sensitive_literal_blocked_and_redacted():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("customers where password=hunter2secret")
        assert out["outcome"] == "blocked_sensitive"
        assert out["sql"] is None
        assert "hunter2secret" not in str(app.store.history())


def test_ask_sql_only_does_not_execute():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("give me SQL for how many customers")
        assert out["intent"] == "sql_only"
        assert out["sql"] and "COUNT" in out["sql"].upper()
        assert out["rows"] == [] and out["live"] is False


def test_ask_answer_chart_and_provenance_cost():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("how many customers are there?")
        assert out["rows"] == [[200]] and out["live"] is True
        assert out["provenance"]["source_tables"] == ["customers"]
        assert out["cost"]["tokens"] >= 0
        assert out["calibrated_confidence"]["score"] > 0.35
        chart = app.engine.ask("chart orders by status")
        assert chart["intent"] == "chart" and chart["chart"]["chart_type"] == "bar"
        assert chart["rows"] and chart["insights"] is not None


def test_semantic_cache_second_ask_is_cached():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        first = app.engine.ask("how many orders are there?")
        assert first["cached"] is False
        second = app.engine.ask("how many orders are there?")
        assert second["cached"] is True and second["rows"] == first["rows"]
        # refresh invalidates the cache (catalog version bump)
        app.refresh("values", "orders", "status")
        third = app.engine.ask("how many orders are there?")
        assert third["cached"] is False


def test_conversation_followup_and_memory():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        app.engine.ask("orders by status", session_id="s1")
        out = app.engine.ask("only completed", session_id="s1")
        assert out["followup"] is True
        assert app.store.conversation("s1")


class _FailingLlm:
    def generate_sql(self, system, user):
        raise RuntimeError("model unreachable")


class _LowConfidenceLlm:
    def generate_sql(self, system, user):
        return SqlResult(Intent.ANSWER, "SELECT COUNT(*) AS total FROM orders",
                         "maybe", confidence=0.05)


def test_offline_template_when_llm_down():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        engine = ChatEngine(app.adapter, app.store, _FailingLlm(), app.config)
        out = engine.ask("how many customers are there?")
        assert out["rows"] == [[200]]
        assert out["degraded"] == "llm_unreachable_template"
        out = engine.ask("which customers signed up in Chennai recently")
        assert out["intent"] == "clarify"  # no template -> honest clarify


def test_low_confidence_queues_active_learning():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        engine = ChatEngine(app.adapter, app.store, _LowConfidenceLlm(),
                            app.config)
        out = engine.ask("how many orders are there?")
        # either abstains or answers but queues for labelling
        assert out["outcome"] == "abstained" or out["active_learning_id"]
        if out["outcome"] != "abstained":
            assert app.store.active_learning_queue()


def test_pii_masking_by_role():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)

        class EmailLlm:
            def generate_sql(self, system, user):
                return SqlResult(
                    Intent.ANSWER,
                    "SELECT customer_name, email FROM customers",
                    "list", confidence=0.9)
        engine = ChatEngine(app.adapter, app.store, EmailLlm(), app.config)
        out = engine.ask("show customers", role="analyst")
        assert "email" in out["masked_columns"]
        assert "@example.com" not in str(out["rows"])
        admin = engine.ask("show customers", role="admin")
        assert admin["masked_columns"] == []
        assert "@example.com" in str(admin["rows"])


if __name__ == "__main__":
    run_tests(globals())
