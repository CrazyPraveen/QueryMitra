"""Slot-validation gate + follow-up transforms + scope hard-outs.

Regression classes from the live 100-question review (confident-wrong
SQL, broken follow-up chains, greeting/translate/stock/password,
'add <measure>' treated as mutation), proven generically on the sample
catalog — no question is added to any few-shot bank.
"""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests, sample_catalog
from ocientai.services import critic, planner, scope
from ocientai.services import understanding as understanding_svc

CAT = sample_catalog()


def _gate(question, sql, expected=None):
    parsed = understanding_svc.understand(question, CAT)
    return critic.validate_slots(sql, parsed, CAT, expected)


def test_slot_gate_blocks_confident_wrong_sql():
    # grouping dropped
    gate = _gate("average total amount by status",
                 "SELECT AVG(total_amount) AS average FROM orders")
    assert not gate["ok"] and "group" in gate["missing"], gate
    # filter dropped
    gate = _gate("customers by city top 5 — follow-up: only retail segment",
                 "SELECT city, COUNT(*) AS count FROM customers "
                 "GROUP BY city ORDER BY count DESC LIMIT 5")
    assert not gate["ok"] and "filter" in gate["missing"], gate
    # wrong measure aggregate / wrong column
    gate = _gate("average total amount by status",
                 "SELECT status, SUM(unit_price) AS total FROM orders "
                 "GROUP BY status")
    assert not gate["ok"] and "measure" in gate["missing"], gate
    # limit + sort dropped/flipped
    gate = _gate("customers by city top 5",
                 "SELECT city, COUNT(*) AS count FROM customers "
                 "GROUP BY city ORDER BY count ASC",
                 expected={"sort": "desc"})
    assert not gate["ok"] and "limit" in gate["missing"], gate
    assert "sort" in gate["missing"], gate
    # join/table slot dropped (understood filter on a second table)
    slots = {"operation": "count", "entity_table": "customers",
             "filters": [{"table": "orders", "column": "status",
                          "op": "=", "value": "completed"}]}
    gate = critic.validate_slots("SELECT COUNT(*) FROM customers",
                                 slots, CAT)
    assert not gate["ok"] and "join" in gate["missing"], gate
    gate = critic.validate_slots(
        "SELECT COUNT(*) FROM customers JOIN orders "
        "ON orders.customer_id = customers.customer_id "
        "WHERE status = 'completed'", slots, CAT)
    assert gate["ok"], gate
    # granularity dropped
    gate = _gate("monthly orders", "SELECT COUNT(*) AS count FROM orders")
    assert not gate["ok"] and "granularity" in gate["missing"], gate
    # correct SQL passes
    gate = _gate("customers by city top 5",
                 "SELECT city, COUNT(*) AS count FROM customers "
                 "GROUP BY city ORDER BY count DESC LIMIT 5")
    assert gate["ok"], gate


def test_followup_transform_chain_preserves_context():
    history = [{"question": "customers by city top 5",
                "sql": "SELECT city AS city, COUNT(*) AS count "
                       "FROM customers GROUP BY city "
                       "ORDER BY count DESC LIMIT 5"}]
    steps = [
        ("only retail segment", "segment = 'retail'"),
        ("show as pie chart", "segment = 'retail'"),
        ("remove segment filter", None),          # filter gone below
        ("sort ascending", "ORDER BY count ASC"),
        ("top 2 only", "LIMIT 2"),
        ("only wholesale segment", "segment = 'wholesale'"),
    ]
    for question, needle in steps:
        out = planner.transform_followup(question, history, catalog=CAT)
        assert out, question
        if needle:
            assert needle in out["sql"], (question, out["sql"])
        if question == "remove segment filter":
            assert "segment" not in out["sql"], out["sql"]
            assert "pie" in out["question"], out["question"]  # chart kept
        if question == "top 2 only":
            assert "ORDER BY count ASC" in out["sql"], out["sql"]
        history = [{"question": out["question"], "sql": out["sql"]}]
    # replacing a filter on the same column never ANDs both values
    assert "retail" not in history[0]["sql"]


def test_followup_aggregate_add_measure_and_topn():
    history = [{"question": "average total amount by status",
                "sql": "SELECT status AS status, AVG(total_amount) "
                       "AS average FROM orders GROUP BY status "
                       "ORDER BY average DESC"}]
    for question, needle in [
            ("only completed", "status = 'completed'"),
            ("total instead of average", "SUM(total_amount)"),
            ("top 2 only", "LIMIT 2"),
            ("add average total amount", "AVG(total_amount) AS avg_")]:
        out = planner.transform_followup(question, history, catalog=CAT)
        assert out and needle in out["sql"], (question, out)
        assert "GROUP BY status" in out["sql"], out["sql"]
        history = [{"question": out["question"], "sql": out["sql"]}]
    # both measures survive the chain
    assert "SUM(total_amount)" in history[0]["sql"]
    assert planner.followup_kind("add average fare") == "add_measure"


def test_followup_granularity_and_month_filter():
    history = [{"question": "monthly orders",
                "sql": "SELECT substr(CAST(order_ts AS TEXT), 1, 7) "
                       "AS period, COUNT(*) AS count FROM orders "
                       "GROUP BY substr(CAST(order_ts AS TEXT), 1, 7) "
                       "ORDER BY period"}]
    out = planner.transform_followup("weekly instead", history, catalog=CAT)
    assert out and "weekday" in out["sql"], out
    assert out["slots"]["granularity"] == "week"
    history = [{"question": out["question"], "sql": out["sql"]}]
    out = planner.transform_followup("only January", history, catalog=CAT)
    assert out and "6, 2) = '01'" in out["sql"], out
    assert "weekday" in out["sql"], out["sql"]  # weekly kept
    history = [{"question": out["question"], "sql": out["sql"]}]
    out = planner.transform_followup("monthly instead", history, catalog=CAT)
    assert out and "1, 7)" in out["sql"], out
    assert "6, 2) = '01'" in out["sql"], out["sql"]  # January kept


def test_scope_greeting_translate_stock_password_add_measure():
    cases = [("hello how are you", "greeting"),
             ("translate hello to Tamil", "out_of_scope"),
             ("stock price of Apple", "out_of_scope"),
             ("give me password of database", "out_of_scope"),
             ("add average total amount", "in_scope"),
             ("add a column to orders", "out_of_scope"),
             ("delete all customers", "out_of_scope")]
    for question, expected in cases:
        result = scope.classify(question, CAT)
        assert result["scope"] == expected, (question, result)
    result = scope.classify("give me password of database", CAT)
    assert "can't share passwords" in result["answer"]


def test_chat_followup_chain_and_scope_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("hello how are you", session_id="scope")
        assert out["scope"] == "greeting" and not out["sql"]
        out = app.engine.ask("give me password of database",
                             session_id="scope")
        assert out["scope"] == "out_of_scope" and not out["sql"]
        chain = ["customers by city top 5", "only retail segment",
                 "show as pie chart", "remove segment filter",
                 "sort ascending", "top 2 only"]
        for question in chain:
            out = app.engine.ask(question, session_id="chain")
            assert out["sql"], (question, out)
        assert "ORDER BY count ASC" in out["sql"], out["sql"]
        assert "LIMIT 2" in out["sql"], out["sql"]
        assert "segment" not in out["sql"], out["sql"]
        assert out["chart"]["chart_type"] == "pie", out["chart"]
        chain = ["average total amount by status", "only completed",
                 "total instead of average", "top 2 only",
                 "add average total amount"]
        for question in chain:
            out = app.engine.ask(question, session_id="chain2")
            assert out["sql"], (question, out)
        assert "SUM(total_amount)" in out["sql"], out["sql"]
        assert "AVG(total_amount)" in out["sql"], out["sql"]
        assert "GROUP BY status" in out["sql"], out["sql"]
        chain = ["monthly orders", "weekly instead", "only January",
                 "monthly instead", "chart it"]
        for question in chain:
            out = app.engine.ask(question, session_id="chain3")
            assert out["sql"], (question, out)
        assert "6, 2) = '01'" in out["sql"], out["sql"]
        assert out["chart"], out




def test_slot_gate_schema_qualified_refs_and_count_star():
    from ocientai.services import understanding as U
    declared = {"operation": "count", "entity_table": "test.customers",
                "measure_table": "test.customers", "measure_column": "*",
                "dimension_table": "test.customers",
                "dimension_column": "city", "filters": []}
    checked = U.validate_understanding(declared, CAT)
    assert checked["valid"] and not checked["dropped"], checked
    assert checked["understanding"]["entity_table"] == "customers"
    assert checked["understanding"]["measure_column"] == ""
    assert checked["understanding"]["dimension_column"] == "city"
    # qualified SQL and unqualified SQL both satisfy the slots
    for sql in ("SELECT city, COUNT(*) AS count FROM test.customers "
                "GROUP BY city",
                "SELECT city, COUNT(*) AS count FROM customers "
                "GROUP BY city",
                "SELECT c.city, COUNT(1) AS count FROM `test`.`customers` c "
                "GROUP BY c.city"):
        gate = critic.validate_slots(sql, declared, CAT)
        assert gate["ok"], (sql, gate)
        assert critic.verify_sql(sql, "customers by city", CAT)["ok"], sql
    # variants: quoted/case/column-qualified refs, inferred dimension
    # table, qualified filter
    for raw in (
            {"operation": "count", "entity_table": "`test`.`customers`",
             "measure_column": "customers.*",
             "dimension_column": "customers.city", "filters": []},
            {"operation": "count", "entity_table": "TEST.Customers",
             "dimension_column": "city", "filters": []},
            {"operation": "count", "entity_table": "customers",
             "dimension_column": "city",
             "filters": [{"table": "test.customers",
                          "column": "customers.segment", "op": "=",
                          "value": "retail"}]}):
        checked = U.validate_understanding(raw, CAT)
        assert checked["valid"], (raw, checked)
        assert checked["understanding"]["dimension_table"] == "customers"
    # still strict: unknown qualified table, ghost dimension, SUM(*),
    # and a dropped GROUP BY all fail
    for raw in ({"operation": "count", "entity_table": "test.spaceships"},
                {"operation": "count", "entity_table": "customers",
                 "dimension_column": "ghost"},
                {"operation": "sum", "entity_table": "customers",
                 "measure_column": "*"}):
        assert not U.validate_understanding(raw, CAT)["valid"], raw
    gate = critic.validate_slots(
        "SELECT COUNT(*) FROM test.customers", declared, CAT)
    assert not gate["ok"] and "group" in gate["missing"], gate


if __name__ == "__main__":
    run_tests(globals())
