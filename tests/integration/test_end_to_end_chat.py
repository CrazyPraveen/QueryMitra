"""End-to-end: sample DB -> Run All -> ask (all intents) -> feedback -> learned."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.services.retrieval import retrieve_examples


def test_full_journey_all_intents():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        # before Run All: honest clarify, no guessing
        out = app.engine.ask("how many customers are there?")
        assert out["intent"] == "clarify" and "Run All" in out["answer"]

        summary = app.run("all")
        assert summary["tables"] == 5 and summary["glossary_terms"] > 10
        assert summary["examples"] >= 5 and summary["metrics"] >= 3

        sql_only = app.engine.ask("give me SQL for how many customers")
        assert sql_only["intent"] == "sql_only"
        assert "COUNT" in sql_only["sql"].upper() and sql_only["rows"] == []

        answer = app.engine.ask("how many customers are there?")
        assert answer["intent"] == "answer" and answer["rows"] == [[200]]
        assert answer["live"] is True
        assert answer["provenance"]["source_tables"] == ["customers"]

        chart = app.engine.ask("chart orders by status")
        assert chart["intent"] == "chart"
        assert chart["chart"]["chart_type"] in ("bar", "line", "pie")
        assert chart["rows"] and sum(r[1] for r in chart["rows"]) == 2000

        clarify = app.engine.ask("show me data")
        assert clarify["intent"] == "clarify" and clarify["sql"] is None

        oos = app.engine.ask("what is the weather today?")
        assert oos["scope"] == "out_of_scope" and oos["sql"] is None

        greeting = app.engine.ask("hello")
        assert greeting["scope"] == "greeting" and greeting["sql"] is None

        metadata = app.engine.ask("what tables do you have?")
        assert metadata["intent"] == "metadata_question"
        assert "orders" in metadata["answer"]

        # every question logged with scope/outcome for analytics
        analytics = app.store.question_analytics()
        assert analytics["total"] >= 8
        assert analytics["by_scope"].get("out_of_scope", 0) >= 1
        assert analytics["by_outcome"].get("answered", 0) >= 2


def test_feedback_example_is_learned_and_retrieved():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        question = "how many wholesale customers are there in Chennai?"
        sql = ("SELECT COUNT(*) AS total FROM customers "
               "WHERE segment = 'wholesale' AND city = 'Chennai'")
        assert not any(e["question"] == question for e in app.store.examples())
        app.store.add_feedback(question, sql, 1)
        learned = [e for e in app.store.examples() if e["question"] == question]
        assert learned and learned[0]["source"] == "feedback"
        # dynamic few-shot retrieval now surfaces the learned example
        retrieved = retrieve_examples(
            "wholesale customers in Chennai count", app.store.examples(),
            top_k=5)
        assert any(e["question"] == question for e in retrieved)
        # and the question log makes it available as similar-question context
        app.engine.ask(question)
        similar = app.store.similar_questions(
            "how many wholesale customers in Chennai city?")
        assert similar  # past answered question reused


def test_negative_feedback_does_not_teach():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        before = len(app.store.examples())
        app.store.add_feedback("bad question?", "SELECT wrong", -1)
        assert len(app.store.examples()) == before


def test_session_followup_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        first = app.engine.ask("orders by status", session_id="sess-1")
        assert first["rows"]
        follow = app.engine.ask("only completed", session_id="sess-1")
        assert follow["followup"] is True
        assert app.store.conversation("sess-1")


if __name__ == "__main__":
    run_tests(globals())
