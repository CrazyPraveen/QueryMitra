import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import raises, run_tests, sample_catalog
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services.store import Store


def _store(tmp):
    return Store(str(Path(tmp) / "store.db"))


def test_catalog_round_trip_and_version_bumps():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        assert store.load_catalog() is None and store.catalog_version() == 0
        store.save_catalog(sample_catalog())
        assert store.catalog_version() == 1
        loaded = store.load_catalog()
        assert loaded.table("orders").column("status").distinct_values == \
            ["completed", "pending"]
        assert loaded.joins[0].right_table == "customers"
        store.cache_put("k", "q", {"a": 1})
        store.save_catalog(sample_catalog())  # refresh invalidates cache
        assert store.catalog_version() == 2
        assert store.cache_get("k", 3600) is None


def test_glossary_human_wins_and_versioning():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        store.save_glossary([GlossaryTerm("revenue", "auto def",
                                          maps_to="SUM(orders.total_amount)")])
        term = store.upsert_term(GlossaryTerm("Revenue", "human def",
                                              maps_to="SUM(orders.total_amount)"))
        assert term.source == "human" and term.version == 2
        store.save_glossary([GlossaryTerm("revenue", "auto again",
                                          maps_to="SUM(orders.total_amount)")])
        loaded = {t.term.lower(): t for t in store.load_glossary()}
        assert loaded["revenue"].definition == "human def"
        # delete_glossary_for_table drops auto, keeps human
        store.save_glossary([GlossaryTerm("status", "auto",
                                          maps_to="orders.status")])
        removed = store.delete_glossary_for_table("orders")
        assert removed == 1
        assert {t.term.lower() for t in store.load_glossary()} == {"revenue"}


def test_examples_dedupe_by_table_and_seed_deletion():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        store.add_example("q1", "SELECT 1", source="seed_table", table="orders")
        store.add_example("q1", "SELECT 1", source="seed_table", table="orders")
        store.add_example("q1", "SELECT 1", source="feedback", table="")
        assert len(store.examples()) == 2  # dedupe is per (q, sql, table)
        assert store.examples_by_table() == {"orders": 1}
        assert store.delete_seed_examples("orders") == 1
        assert len(store.examples()) == 1
        assert store.delete_seed_examples("orders") == 0


def test_history_analytics_similar_and_feedback_learning():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        store.add_history("how many customers?", "answer",
                          "SELECT COUNT(*) FROM customers", "200",
                          scope="in_scope", outcome="answered", latency_ms=10)
        store.add_history("how many customers?", "answer",
                          "SELECT COUNT(*) FROM customers", "200",
                          scope="in_scope", outcome="answered", latency_ms=20)
        store.add_history("weather?", "clarify", None, "no",
                          scope="out_of_scope", outcome="out_of_scope")
        history = store.history(limit=2)
        assert len(history) == 2 and history[0]["question"] == "weather?"
        analytics = store.question_analytics()
        assert analytics["total"] == 3
        assert analytics["by_scope"]["in_scope"] == 2
        assert analytics["avg_latency_ms"] == 15.0
        assert analytics["top_repeated"][0]["count"] == 2
        assert analytics["recent_unanswered"][0]["question"] == "weather?"
        similar = store.similar_questions("how many customers by city?")
        assert similar and "customers" in similar[0]["question"]
        # positive feedback teaches an example; negative does not
        store.add_feedback("how many customers?",
                           "SELECT COUNT(*) FROM customers", 1)
        assert any(e["source"] == "feedback" for e in store.examples())
        store.add_feedback("bad q", "SELECT x", -1)
        assert not any(e["question"] == "bad q" for e in store.examples())
        assert store.history()[2]["feedback"] == 1 or \
            any(h["feedback"] == 1 for h in store.history())
        assert len(store.feedback_rows()) == 2


def test_metrics_conversation_preferences():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        store.save_metrics([{"name": "revenue", "expression": "SUM(x)",
                             "source": "auto"}])
        store.upsert_metric({"name": "revenue", "expression": "SUM(y)"})
        store.save_metrics([{"name": "revenue", "expression": "SUM(z)",
                             "source": "auto"}])
        assert store.load_metrics()[0]["expression"] == "SUM(y)"  # human wins
        store.add_turn("", "q", "SELECT 1", "a")  # no session: ignored
        store.add_turn("s1", "q1", "SELECT 1", "a1")
        store.add_turn("s1", "q2", "SELECT 2", "a2")
        convo = store.conversation("s1")
        assert [c["question"] for c in convo] == ["q2", "q1"]  # newest first
        assert store.conversation("unknown") == []
        assert store.get_preference("missing", "d") == "d"
        store.set_preference("k", "v1"); store.set_preference("k", "v2")
        assert store.get_preference("k") == "v2"


def test_active_learning_cache_eval_audit_alerts_saved():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        item_id = store.queue_active_learning("unsure?", "SELECT 1", 0.3, "low")
        assert store.active_learning_queue()[0]["id"] == item_id
        labelled = store.label_active_learning(item_id, "SELECT COUNT(*) FROM orders")
        assert labelled["status"] == "labelled"
        assert store.active_learning_queue() == []
        assert any(e["source"] == "active_learning" for e in store.examples())
        with raises(ValueError, "no active-learning"):
            store.label_active_learning(9999, "SELECT 1")
        store.cache_put("k", "q", {"answer": "x"})
        assert store.cache_get("k", 3600) == {"answer": "x"}
        assert store.cache_get("k", -1) is None  # expired ttl
        assert store.cache_get("missing", 3600) is None
        store.record_eval("m1", {"execution_accuracy": 0.9, "passed": 9,
                                 "total": 10, "results": []})
        assert store.eval_history()[0]["accuracy"] == 0.9
        store.add_audit("127.0.0.1", "GET /api/catalog", 200, "x" * 900)
        audit = store.audit()
        assert audit[0]["status"] == 200 and len(audit[0]["detail"]) == 500
        alert_id = store.add_alert({"metric": "revenue", "current": 1,
                                    "baseline": 2, "change_pct": -50,
                                    "severity": "high", "message": "drop"})
        assert store.alerts()[0]["id"] == alert_id
        saved = store.save_question("daily", "how many orders?", "SELECT 1")
        assert store.saved_questions()[0]["id"] == saved["id"]
        store.log_run("all", "ok", "detail")  # must not raise


def test_history_candidates_approve_reject_dedupe():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        cid = store.queue_history_candidate(
            "how many orders?", "SELECT COUNT(*) FROM orders WHERE status = ?",
            "key1", ["orders"], 3, 3.5)
        assert cid is not None
        assert store.queue_history_candidate(
            "dup", "SELECT 1", "key1", ["orders"], 1, 1.0) is None
        candidates = store.history_candidates()
        assert candidates[0]["tables"] == ["orders"]
        decided = store.decide_history_candidate(cid, approve=True)
        assert decided["status"] == "approved"
        assert any(e["source"] == "history" and e["table"] == "orders"
                   for e in store.examples())
        cid2 = store.queue_history_candidate("q2", "SELECT 2", "key2", [], 1, 1.0)
        assert store.decide_history_candidate(cid2, approve=False)["status"] \
            == "rejected"
        assert not any(e["question"] == "q2" for e in store.examples())
        with raises(ValueError, "no history candidate"):
            store.decide_history_candidate(9999, approve=True)


def test_store_creates_parent_dirs_and_memory_mode():
    with tempfile.TemporaryDirectory() as tmp:
        nested = Path(tmp) / "a" / "b" / "store.db"
        Store(str(nested)).log_run("x", "ok")
        assert nested.exists()
    memory = Store(":memory:")
    memory.add_example("q", "SELECT 1")
    assert len(memory.examples()) == 1


if __name__ == "__main__":
    run_tests(globals())
