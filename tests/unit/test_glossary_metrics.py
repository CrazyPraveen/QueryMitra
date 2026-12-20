import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import raises, run_tests, sample_catalog
from ocientai.domain.catalog import Catalog, Column, Table
from ocientai.services import metrics as m
from ocientai.services import pipeline
from ocientai.services.store import Store


def test_generate_glossary_entities_columns_metrics():
    terms = pipeline.generate_glossary(sample_catalog())
    by_term = {t.term: t for t in terms}
    assert by_term["customer"].kind == "entity"
    assert by_term["customer"].maps_to == "customers"
    assert "client" in by_term["customer"].synonyms
    assert by_term["city"].maps_to == "customers.city"
    assert "Chennai" in by_term["city"].definition  # values in definition
    metric_terms = [t for t in terms if t.kind == "metric"]
    assert any(t.maps_to == "SUM(orders.total_amount)" for t in metric_terms)
    # deduped by term
    assert len(by_term) == len(terms)
    assert pipeline.generate_glossary(Catalog()) == []


def test_seed_metrics_canonical_expressions():
    metrics = m.seed_metrics(sample_catalog())
    by_name = {x["name"]: x for x in metrics}
    assert by_name["revenue"]["expression"] == "SUM(orders.total_amount)"
    assert "completed" in by_name["revenue"]["definition"]
    assert by_name["order_count"]["expression"].startswith("COUNT(orders.")
    # regression: order_count must count orders, not order_items line rows
    from ocientai.domain.catalog import Column as _Col, Table as _Tbl
    with_items = sample_catalog()
    with_items.tables.insert(0, _Tbl("order_items", columns=[
        _Col("order_id", "INTEGER"), _Col("line_amount", "REAL")]))
    seeded = {x["name"]: x for x in m.seed_metrics(with_items)}
    assert seeded["order_count"]["table"] == "orders"
    assert by_name["customer_count"]["expression"].startswith("COUNT(customers.")
    assert by_name["average_order_value"]["expression"] == "AVG(orders.total_amount)"
    assert all(x["source"] == "auto" for x in metrics)
    assert m.seed_metrics(Catalog()) == []
    # revenue template must not attach to a non-orders table; instead the
    # catalog gets generic seeds named from its own words
    odd = Catalog(tables=[Table("invoices", columns=[Column("amount", "REAL")])])
    odd_metrics = {x["name"]: x for x in m.seed_metrics(odd)}
    assert "revenue" not in odd_metrics
    assert odd_metrics["total_amount"]["expression"] == "SUM(invoices.amount)"
    assert odd_metrics["invoice_count"]["expression"].startswith("COUNT(")


def test_match_metrics_by_name_and_synonym():
    metrics = m.seed_metrics(sample_catalog())
    assert [x["name"] for x in m.match_metrics("total revenue by status", metrics)] \
        == ["revenue"]
    assert any(x["name"] == "revenue"
               for x in m.match_metrics("sales by channel", metrics))
    assert any(x["name"] == "average_order_value"
               for x in m.match_metrics("what is our aov?", metrics))
    assert m.match_metrics("frobnicate", metrics) == []
    assert m.match_metrics("revenue", []) == []


def test_metric_prompt():
    assert m.metric_prompt([]) == ""
    prompt = m.metric_prompt([x for x in m.seed_metrics(sample_catalog())
                              if x["name"] == "revenue"])
    assert "must reuse" in prompt and "METRIC revenue = SUM(orders.total_amount)" in prompt


def test_run_glossary_requires_catalog_and_seeds_metrics():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        with raises(RuntimeError, "run metadata first"):
            pipeline.run_glossary(store)
        store.save_catalog(sample_catalog())
        terms = pipeline.run_glossary(store)
        assert terms and store.load_metrics()
        # human metric wins over auto re-seed
        store.upsert_metric({"name": "revenue",
                             "expression": "SUM(orders.total_amount)",
                             "definition": "human def", "synonyms": [],
                             "table": "orders"})
        pipeline.run_glossary(store)
        revenue = next(x for x in store.load_metrics() if x["name"] == "revenue")
        assert revenue["definition"] == "human def" and revenue["source"] == "human"


def test_pii_tagging_and_humanise():
    assert pipeline._pii_tag("email") == "email"
    assert pipeline._pii_tag("customer_email") == "email"
    assert pipeline._pii_tag("phone_number") == "phone"
    assert pipeline._pii_tag("customer_name") == "name"
    assert pipeline._pii_tag("aadhaar_no") == "government_id"
    assert pipeline._pii_tag("card_no") == "payment"
    assert pipeline._pii_tag("status") == ""
    assert pipeline._humanise("total_amount") == "total amount"


def test_infer_joins_from_pk_names_without_duplicates():
    cat = sample_catalog()
    cat.joins = []
    joins = pipeline._infer_joins(cat)
    assert any(j.left_table == "orders" and j.right_table == "customers"
               and j.source == "inferred" for j in joins)
    again = pipeline._infer_joins(Catalog(tables=cat.tables, joins=joins))
    assert len(again) == len(joins)  # no duplicates added





def test_seed_metrics_and_glossary_catalog_derived_non_commerce():
    """Hospital schema: generic seeds only, no revenue/order/customer."""
    hospital = Catalog(tables=[
        Table("patients", columns=[
            Column("patient_id", "INTEGER", is_primary_key=True),
            Column("ward", "TEXT", distinct_count=2,
                   distinct_values=["ICU", "General"])]),
        Table("admissions", columns=[
            Column("admission_id", "INTEGER", is_primary_key=True),
            Column("patient_id", "INTEGER"),
            Column("bed_days", "INTEGER"),
            Column("bill_amount", "REAL")])])
    metrics = {x["name"]: x for x in m.seed_metrics(hospital)}
    assert metrics["patient_count"]["expression"] == \
        "COUNT(patients.patient_id)"
    assert metrics["total_bed_days"]["expression"] == \
        "SUM(admissions.bed_days)"
    assert metrics["average_bill_amount"]["expression"] == \
        "AVG(admissions.bill_amount)"
    for business in ("revenue", "order_count", "customer_count",
                     "average_order_value"):
        assert business not in metrics
    assert not any("revenue" in syn or "sales" in syn
                   for x in metrics.values() for syn in x["synonyms"])
    terms = pipeline.generate_glossary(hospital)
    metric_terms = {t.term: t for t in terms if t.kind == "metric"}
    assert metric_terms["total bed days"].maps_to == \
        "SUM(admissions.bed_days)"
    assert "revenue" not in metric_terms["total bill amount"].synonyms
    # substring trap: reorder_points is not an orders table
    trap = Catalog(tables=[Table("reorder_points", columns=[
        Column("amount", "REAL"),
        Column("status", "TEXT", distinct_values=["open"])])])
    assert "revenue" not in {x["name"] for x in m.seed_metrics(trap)}
if __name__ == "__main__":
    run_tests(globals())
