"""LLM-declared slot classes: comma multi-refs, derived aliases,
expression grouping, advisory sort, metadata no-SQL, follow-up
inheritance. Generic catalog refs only; no few-shot additions."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, make_app, run_tests, sample_catalog
from ocientai.adapters.llm_common import parse_structured
from ocientai.domain.catalog import Catalog, Column, Table
from ocientai.domain.models import Intent, SqlResult
from ocientai.services import critic
from ocientai.services import understanding as u

CAT = sample_catalog()
HOSP = Catalog(adapter="sqlite", tables=[Table(name="patients", columns=[
    Column("patient_id", "INTEGER", is_primary_key=True),
    Column("ward", "TEXT"), Column("admitted_at", "TEXT"),
    Column("bill_amount", "REAL"), Column("paid_amount", "REAL")])])

def _check(raw, sql, catalog=CAT):
    checked = u.validate_understanding(raw, catalog, sql=sql)
    assert not checked["dropped"], checked
    gate = critic.validate_slots(sql, checked["understanding"], catalog)
    assert gate["ok"], gate
    return checked

def test_comma_multi_measure_and_dimension():
    _check({"operation": "sum", "entity_table": "orders",
            "measure_table": "orders", "measure_column": "total_amount, order_id",
            "dimension_table": "orders", "dimension_column": "status",
            "filters": []},
           "SELECT status, SUM(total_amount) AS t, SUM(order_id) AS o "
           "FROM orders GROUP BY status")
    _check({"operation": "count", "entity_table": "customers",
            "dimension_column": "city, segment", "filters": []},
           "SELECT city, segment, COUNT(*) AS n FROM customers "
           "GROUP BY city, segment")

def test_expression_and_derived_aliases():
    _check({"operation": "avg", "entity_table": "patients",
            "measure_column": "bill_amount - paid_amount", "filters": []},
           "SELECT AVG(bill_amount - paid_amount) AS due FROM patients", HOSP)
    _check({"operation": "count", "entity_table": "customers",
            "measure_column": "customer_count",
            "dimension_column": "city_bucket", "filters": []},
           "SELECT CASE WHEN city='Chennai' THEN 'south' ELSE 'other' END "
           "AS city_bucket, COUNT(*) AS customer_count FROM customers "
           "GROUP BY city_bucket")
    # truly unknown still dropped
    bad = u.validate_understanding(
        {"operation": "count", "entity_table": "customers",
         "dimension_column": "spaceship", "filters": []}, CAT,
        sql="SELECT COUNT(*) FROM customers")
    assert bad["dropped"], bad

def test_expression_grouping_and_filter_redundant():
    _check({"operation": "count", "entity_table": "orders",
            "dimension_column": "order_ts", "granularity": "month",
            "filters": []},
           "SELECT strftime('%Y-%m', order_ts) AS month, COUNT(*) AS n "
           "FROM orders GROUP BY month")
    _check({"operation": "count", "entity_table": "customers",
            "dimension_column": "city",
            "filters": [{"table": "customers", "column": "city",
                         "op": "=", "value": "Chennai"}]},
           "SELECT COUNT(*) AS n FROM customers WHERE city='Chennai'")

def test_advisory_sort_and_metadata_parse():
    slots = {"operation": "count", "entity_table": "customers",
             "dimension_column": "city", "sort": "desc",
             "detail": {"sort_advisory": True}, "filters": []}
    gate = critic.validate_slots(
        "SELECT city, COUNT(*) n FROM customers GROUP BY city", slots, CAT)
    assert gate["ok"], gate
    result = parse_structured(
        '{"intent":"answer","sql":null,"explanation":"columns are...",'
        '"confidence":0.9,"understanding":{"intent":"answer"}}')
    assert result.intent is Intent.EXPLAIN and result.sql is None

class Fake:
    def __init__(self, results): self.results = list(results)
    def generate_sql(self, system, user): return self.results.pop(0)

def test_llm_only_metadata_and_followup_inheritance():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        app.engine.llm = Fake([
            SqlResult(intent=Intent.EXPLAIN, sql=None,
                      explanation="cols", confidence=0.9, understanding={}),
            SqlResult(intent=Intent.ANSWER,
                      sql="SELECT city, COUNT(*) AS n FROM customers GROUP BY city",
                      explanation="by city", confidence=0.9,
                      understanding={"operation": "count",
                                     "entity_table": "customers",
                                     "dimension_column": "city", "filters": []}),
            SqlResult(intent=Intent.ANSWER,
                      sql="SELECT * FROM customers WHERE segment='wholesale'",
                      explanation="wholesale", confidence=0.9,
                      understanding={"operation": "list",
                                     "entity_table": "customers",
                                     "filters": [{"table": "customers",
                                                  "column": "segment",
                                                  "op": "=", "value": "wholesale"}]}),
        ])
        with env(OA_LLM_ONLY="1"):
            out = app.engine.ask("what columns does customers have?")
            assert out["intent"] == "metadata_question" and "city" in out["answer"], out
            out = app.engine.ask("customers by city", session_id="s1")
            assert out["rows"], out
            out = app.engine.ask("wholesale only", session_id="s1")
            assert out["outcome"] == "slot_validation_clarify", out

if __name__ == "__main__":
    run_tests(globals())
