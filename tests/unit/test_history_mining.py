import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_config, run_tests
from ocientai.services import history_mining as hm
from ocientai.services.store import Store


def test_parameterise_and_normalise_redact_literals():
    sql = "SELECT * FROM orders WHERE city = 'Chennai' AND amount > 100.5"
    assert hm.parameterise(sql) == \
        "SELECT * FROM orders WHERE city = ? AND amount > ?"
    assert hm.parameterise("SELECT * FROM t WHERE id IN (1, 2, 3)") == \
        "SELECT * FROM t WHERE id IN (?)"
    assert hm.normalise("  SELECT 1; -- comment\n") == "SELECT ?"
    assert hm.normalise("SELECT /* hint */ 1") == "SELECT ?"
    assert hm.normalise("SELECT x FROM t; -- trailing\n", redact=False) == \
        "SELECT x FROM t"
    assert hm.normalise(sql, redact=False).count("Chennai") == 1
    # same structure, different literals -> same key
    assert hm.structure_key("SELECT * FROM t WHERE x = 'a'") == \
        hm.structure_key("select * from t where x = 'b'")


def test_extract_tables():
    assert hm.extract_tables(
        "SELECT * FROM orders o JOIN customers c ON o.customer_id = c.id") == \
        ["orders", "customers"]
    assert hm.extract_tables("SELECT * FROM sales.orders") == ["orders"]
    assert hm.extract_tables("SELECT 1") == []


def test_is_candidate_filters():
    assert hm.is_candidate({"sql": "SELECT * FROM orders"})
    assert hm.is_candidate({"query": "WITH x AS (SELECT 1) SELECT * FROM x"})
    assert not hm.is_candidate({"sql": "DELETE FROM orders"})
    assert not hm.is_candidate({"sql": ""})
    assert not hm.is_candidate({})
    assert not hm.is_candidate({"sql": "SELECT * FROM sys.completed_queries"})
    assert not hm.is_candidate({"sql": "SELECT * FROM information_schema.tables"})
    assert not hm.is_candidate({"sql": "SELECT *** FROM orders"})
    assert not hm.is_candidate({"sql": "SELECT 1", "status": "failed"})
    assert not hm.is_candidate({"sql": "SELECT 1", "error": "timeout"})
    assert hm.is_candidate({"sql": "SELECT 1", "status": "completed"})


def test_template_and_reverse_questions():
    q = hm.template_question("SELECT COUNT(*) FROM orders")
    assert q == "how many orders are there?"
    q = hm.template_question(
        "SELECT status, SUM(total_amount) FROM orders GROUP BY status")
    assert "total total amount" in q and "by status" in q
    q = hm.template_question(
        "SELECT * FROM orders JOIN customers ON orders.customer_id = customers.id "
        "WHERE status = 'completed'")
    assert "joined with customers" in q and "filtered by status" in q

    class FakeLlm:
        def generate_text(self, system, user):
            return '"How many orders were placed"'
    assert hm.reverse_question("SELECT COUNT(*) FROM orders", FakeLlm()) == \
        "How many orders were placed?"

    class BrokenLlm:
        def generate_text(self, system, user):
            raise RuntimeError("down")
    assert hm.reverse_question("SELECT COUNT(*) FROM orders", BrokenLlm()) == \
        "how many orders are there?"
    assert hm.reverse_question("SELECT COUNT(*) FROM orders", None) == \
        "how many orders are there?"


def _config(tmp, **mining):
    cfg = make_config(tmp)
    object.__setattr__(cfg, "history_mining",
                       {**(cfg.history_mining or {}), **mining})
    return cfg


ROWS = [
    {"sql": "SELECT status, COUNT(*) FROM orders WHERE channel = 'app' "
            "GROUP BY status"},
    {"sql": "SELECT status, COUNT(*) FROM orders WHERE channel = 'web' "
            "GROUP BY status"},
    {"sql": "SELECT COUNT(*) FROM customers"},
    {"sql": "DELETE FROM orders"},
    {"sql": "SELECT * FROM sys.completed_queries"},
]


def test_mine_history_dedupes_ranks_queues():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        result = hm.mine_history(None, store, _config(tmp), rows=ROWS)
        assert result["enabled"] and result["fetched"] == 5
        assert result["kept"] == 3 and result["structures"] == 2
        assert result["queued"] == 2
        candidates = store.history_candidates()
        # most frequent structure first, literals redacted before storing
        assert candidates[0]["frequency"] == 2
        assert "'app'" not in candidates[0]["sql"] and "?" in candidates[0]["sql"]
        # mining again queues nothing new (already queued structures)
        again = hm.mine_history(None, store, _config(tmp), rows=ROWS)
        assert again["queued"] == 0


def test_mine_history_disabled_auto_approve_min_frequency():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        disabled = hm.mine_history(None, store, _config(tmp, enabled=False),
                                   rows=ROWS)
        assert disabled == {"enabled": False, "queued": 0, "candidates": []}
        result = hm.mine_history(None, store,
                                 _config(tmp, min_frequency=2), rows=ROWS)
        assert result["queued"] == 1  # only the repeated structure
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        result = hm.mine_history(None, store,
                                 _config(tmp, auto_approve=True), rows=ROWS)
        assert result["auto_approved"] >= 1  # count (v1.4)
        assert store.history_candidates() == []  # all decided
        assert any(e["source"] == "history" for e in store.examples())


def test_mine_history_from_adapter_fetch():
    class FakeAdapter:
        def fetch_query_history(self, limit=500, source="auto"):
            assert limit == 2000
            return ROWS
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        result = hm.mine_history(FakeAdapter(), store, _config(tmp))
        assert result["queued"] == 2
        # adapter without history support -> empty, no crash
        result = hm.mine_history(object(), store, _config(tmp))
        assert result["fetched"] == 0 and result["queued"] == 0


if __name__ == "__main__":
    run_tests(globals())
