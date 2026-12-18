"""Completed-query history mining: filter, redact, dedupe, queue, approve."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
os.environ["QM_LLM_PROVIDER"] = "mock"

from querymitra.adapters.generic_dbapi import GenericDbApiAdapter
from querymitra.api.server import App
from querymitra.config import load_config
from querymitra.services import history_mining as hm
from querymitra.services.sample import create_sample_db
from querymitra.services.store import Store

ROOT = Path(__file__).parents[1]

FAKE_ROWS = [
    # Ocient stores sql lowercase; same structure, different literals -> dedupe
    {"sql": "select status, count(*) as orders from orders where channel = 'app' group by status"},
    {"sql": "select status, count(*) as orders from orders where channel = 'web' group by status"},
    {"sql": "select city, sum(total_amount) as revenue from orders join customers "
            "on orders.customer_id = customers.customer_id group by city"},
    {"sql": "select * from sys.completed_queries"},                    # system: filtered
    {"sql": "select * from information_schema.columns"},              # system: filtered
    {"sql": "delete from orders where order_id = 5"},                  # write: filtered
    {"sql": "select email from customers where email = 'a@b.com'", "status": "failed"},
    {"sql": "select count(*) from customers where city = 'Chennai'"},
]


def make_config(tmp):
    config = load_config(ROOT / "config" / "app.toml")
    object.__setattr__(config, "store_path", str(Path(tmp) / "store.db"))
    return config


def test_filter_redact_dedupe_rank_queue():
    with tempfile.TemporaryDirectory() as tmp:
        config, store = make_config(tmp), Store(str(Path(tmp) / "store.db"))
        result = hm.mine_history(adapter=None, store=store, config=config,
                                 rows=FAKE_ROWS)
        assert result["fetched"] == 8 and result["kept"] == 4, result
        assert result["structures"] == 3 and result["queued"] == 3, result
        queue = store.history_candidates()
        assert len(queue) == 3
        top = queue[0]  # most frequent structure first
        assert top["frequency"] == 2 and top["tables"] == ["orders"]
        assert "'app'" not in top["sql"] and "?" in top["sql"]  # literals redacted
        assert top["question"].endswith("?")
        # re-mining does not duplicate queue entries
        again = hm.mine_history(adapter=None, store=store, config=config,
                                rows=FAKE_ROWS)
        assert again["queued"] == 0 and len(store.history_candidates()) == 3


def test_approve_becomes_history_example_reject_does_not():
    with tempfile.TemporaryDirectory() as tmp:
        config, store = make_config(tmp), Store(str(Path(tmp) / "store.db"))
        hm.mine_history(adapter=None, store=store, config=config, rows=FAKE_ROWS)
        queue = store.history_candidates()
        approved = store.decide_history_candidate(queue[0]["id"], approve=True)
        assert approved["status"] == "approved"
        history_examples = [e for e in store.examples() if e["source"] == "history"]
        assert history_examples and history_examples[0]["table"] == "orders"
        store.decide_history_candidate(queue[1]["id"], approve=False)
        assert len(store.history_candidates()) == 1  # one still pending


def test_template_and_llm_reverse_questions():
    sql = "SELECT city, SUM(total_amount) FROM orders GROUP BY city"
    assert "total" in hm.template_question(sql)
    assert hm.template_question("SELECT COUNT(*) FROM customers").startswith("how many")

    class FakeLlm:
        def generate_text(self, system, user):
            return "Revenue by city?"
    assert hm.reverse_question(sql, llm=FakeLlm()) == "Revenue by city?"

    class BrokenLlm:
        def generate_text(self, system, user):
            raise RuntimeError("down")
    assert hm.reverse_question(sql, llm=BrokenLlm()).endswith("?")


def test_ocient_and_pg_history_sources_with_fakes():
    executed = []

    class FakeCursor:
        description = [("sql",)]
        def execute(self, query):
            executed.append(query)
            self._rows = [("select count(*) from orders",)]
        def fetchall(self):
            return self._rows

    class FakeConn:
        def cursor(self):
            return FakeCursor()
        def close(self):
            pass

    ocient = GenericDbApiAdapter("ocient", connect=lambda: FakeConn())
    rows = ocient.fetch_query_history(limit=10)
    assert len(rows) == 2  # completed + persistent
    assert any("sys.completed_queries " in q or "sys.completed_queries limit" in q.lower()
               for q in executed)
    assert any("sys.completed_queries_persistent" in q for q in executed)

    executed.clear()
    pg = GenericDbApiAdapter("postgres", connect=lambda: FakeConn())
    pg.fetch_query_history(limit=10)
    assert any("pg_stat_statements" in q for q in executed)

    mysql = GenericDbApiAdapter("mysql", connect=lambda: FakeConn())
    assert mysql.fetch_query_history() == []  # no history source


def test_app_mine_history_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        app = App(make_config(tmp), db, adapter_name="sqlite")
        app.run("all")
        # sqlite has no completed-query history source: clean no-op
        result = app.mine_history()
        assert result["fetched"] == 0 and result["queued"] == 0


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
    print("all history-mining tests passed")
