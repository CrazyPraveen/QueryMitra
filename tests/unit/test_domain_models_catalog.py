import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import raises, run_tests, sample_catalog
from dataclasses import FrozenInstanceError
from ocientai.domain.catalog import Catalog, Column, GlossaryTerm, Join, Table
from ocientai.domain.models import ChartSpec, Intent, SqlResult


def test_intent_values_are_stable_strings():
    assert [i.value for i in Intent] == [
        "sql_only", "answer", "chart", "table", "explain", "compare",
        "metadata_question", "clarify", "forecast", "anomaly", "report",
        "troubleshoot", "data_quality", "followup", "correction"]
    assert Intent("sql_only") is Intent.SQL_ONLY
    assert isinstance(Intent.ANSWER, str)
    with raises(ValueError):
        Intent("nonsense")


def test_sql_result_valid_shapes():
    SqlResult(Intent.ANSWER, "SELECT 1", "ok", confidence=0.5).validate()
    SqlResult(Intent.CLARIFY, None, "which table?").validate()
    SqlResult(Intent.METADATA, None, "tables...").validate()
    SqlResult(Intent.EXPLAIN, None, "means...").validate()
    SqlResult(Intent.ANSWER, "  (SELECT 1)", "paren", confidence=1.0).validate()
    SqlResult(Intent.ANSWER, "WITH x AS (SELECT 1) SELECT * FROM x", "cte",
              confidence=0.0).validate()
    r = SqlResult(Intent.CHART, "SELECT a,b FROM t", "c",
                  chart=ChartSpec("bar", "a", "b"))
    r.validate(); assert r.chart.title == "" and r.assumptions == []


def test_sql_result_rejects_bad_confidence_and_missing_sql():
    for conf in (-0.1, 1.01):
        with raises(ValueError, "confidence"):
            SqlResult(Intent.ANSWER, "SELECT 1", "", confidence=conf).validate()
    for intent in (Intent.SQL_ONLY, Intent.ANSWER, Intent.CHART,
                   Intent.TABLE, Intent.COMPARE):
        with raises(ValueError, "requires sql"):
            SqlResult(intent, None, "").validate()
        with raises(ValueError, "requires sql"):
            SqlResult(intent, "", "").validate()


def test_sql_result_rejects_writes_and_chart_without_spec():
    for sql in ("DELETE FROM t", "insert into t values (1)", "DROP TABLE t",
                "UPDATE t SET x=1"):
        with raises(ValueError, "read-only"):
            SqlResult(Intent.ANSWER, sql, "").validate()
    with raises(ValueError, "chart spec"):
        SqlResult(Intent.CHART, "SELECT a FROM t", "").validate()


def test_models_are_frozen():
    r = SqlResult(Intent.ANSWER, "SELECT 1", "")
    with raises(FrozenInstanceError):
        r.sql = "SELECT 2"
    with raises(FrozenInstanceError):
        ChartSpec("bar", "a", "b").x = "z"


def test_table_qualified_and_column_lookup():
    assert Table("orders").qualified == "orders"
    assert Table("orders", schema="main").qualified == "orders"
    assert Table("orders", schema="").qualified == "orders"
    assert Table("orders", schema="sales").qualified == "sales.orders"
    t = Table("t", columns=[Column("Status", "TEXT")])
    assert t.column("status").name == "Status"
    assert t.column("STATUS") is t.columns[0]
    assert t.column("missing") is None
    assert Table("empty").column("x") is None


def test_catalog_lookup_by_name_and_qualified():
    cat = sample_catalog()
    assert cat.table("ORDERS").name == "orders"
    assert cat.table("nope") is None
    cat.tables.append(Table("events", schema="analytics"))
    assert cat.table("analytics.events").name == "events"
    assert cat.table("events").schema == "analytics"
    assert Catalog().table("x") is None and Catalog().tables == []


def test_column_and_glossary_defaults():
    c = Column("amount")
    assert c.data_type == "" and c.nullable and not c.is_primary_key
    assert c.distinct_values == [] and c.distinct_count is None and c.pii_tag == ""
    # mutable defaults must not be shared between instances
    c.distinct_values.append("x"); c.histogram.append(1)
    assert Column("other").distinct_values == []
    g = GlossaryTerm("revenue", "money in")
    assert g.synonyms == [] and g.maps_to == "" and g.kind == "term"
    assert g.source == "auto" and g.version == 1
    j = Join("a", "x", "b", "y")
    assert j.source == "inferred"


if __name__ == "__main__":
    run_tests(globals())
