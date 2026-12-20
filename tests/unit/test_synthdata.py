import json, random, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests
from ocientai.services import synthdata as sd
from ocientai.services.pipeline import generate_glossary
from ocientai.services.sample import create_sample_db


def _catalog(tmp):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    return db, sd.build_catalog(db)


def test_build_catalog_timekeys_joins_values():
    with tempfile.TemporaryDirectory() as tmp:
        _db, cat = _catalog(tmp)
    assert {t.name for t in cat.tables} == {
        "customers", "products", "orders", "order_items", "events"}
    assert cat.table("orders").time_key == "order_ts"
    assert cat.table("orders").clustering_key == ["customer_id"]
    assert cat.table("orders").row_count == 2000
    assert "Chennai" in cat.table("customers").column("city").distinct_values
    # PII-ish columns never carry distinct values into synthetic prompts
    assert cat.table("customers").column("email").distinct_values == []
    assert len(cat.joins) == 4


def test_generate_candidates_families_and_sql_valid():
    with tempfile.TemporaryDirectory() as tmp:
        _db, cat = _catalog(tmp)
        candidates = sd.generate_candidates(cat, random.Random(42))
    assert len(candidates) > 100
    families = {c.family for c in candidates}
    assert len(families) >= 8
    from ocientai.services.guardrails import validate_sql
    for cand in candidates:
        if cand.sql:
            validate_sql(cand.sql)  # every generated SQL is read-only valid
        else:
            assert cand.intent == "clarify"


def test_apply_intents_expands_grouped_more_than_scalar():
    scalar = sd.Example("how many customers", "answer",
                        "SELECT COUNT(*) FROM customers", "count", "count")
    grouped = sd.Example("orders by status", "answer",
                         "SELECT status, COUNT(*) FROM orders GROUP BY status",
                         "grouped", "group")
    clarify = sd.Example("show data", "clarify", None, "vague", "clarify")
    out = sd.apply_intents([scalar, grouped, clarify], random.Random(1))
    intents = [e.intent for e in out]
    assert intents.count("clarify") == 1
    assert set(intents) == {"answer", "sql_only", "chart", "table", "clarify"}
    chart = next(e for e in out if e.intent == "chart")
    assert chart.chart and chart.chart["chart_type"] == "bar"
    assert all(e.question[0].isupper() for e in out if e.intent != "clarify")


def test_execution_filter_keeps_only_runnable():
    with tempfile.TemporaryDirectory() as tmp:
        db, _cat = _catalog(tmp)
        examples = [
            sd.Example("count customers", "answer",
                       "SELECT COUNT(*) FROM customers", "", "count"),
            sd.Example("count customers", "answer",
                       "SELECT COUNT(*) FROM customers", "", "count"),  # dup
            sd.Example("bad table", "answer", "SELECT * FROM nope", "", "bad"),
            sd.Example("write", "answer", "DELETE FROM customers", "", "bad"),
            sd.Example("empty", "answer",
                       "SELECT city FROM customers WHERE city = 'Nowhere'",
                       "", "empty"),
            sd.Example("vague", "clarify", None, "", "clarify"),
            sd.Example("clarify with sql", "clarify", "SELECT 1", "", "bad"),
        ]
        kept, stats = sd.execution_filter(examples, db)
    assert stats["candidates"] == 7 and stats["kept"] == 2
    assert stats["rejected"]["duplicate"] == 1
    assert stats["rejected"]["guardrail_reject"] == 1
    assert {e.question for e in kept} == {"count customers", "vague"}


def test_sft_row_and_hard_negative_dpo():
    with tempfile.TemporaryDirectory() as tmp:
        _db, cat = _catalog(tmp)
        glossary = generate_glossary(cat)
        ex = sd.Example("revenue by status", "answer",
                        "SELECT status, SUM(total_amount) FROM orders "
                        "GROUP BY status", "rev", "group")
        row = sd.to_sft_row(ex, cat, glossary)
        assert [m["role"] for m in row["messages"]] == [
            "system", "user", "assistant"]
        assert "TABLE orders" in row["messages"][1]["content"]
        assistant = json.loads(row["messages"][2]["content"])
        assert assistant["sql"] == ex.sql and assistant["confidence"] == 0.95
        pairs = sd.hard_negative_dpo([ex], cat, glossary)
        assert pairs and pairs[0]["chosen"] != pairs[0]["rejected"]
        assert sd.hard_negative_dpo([], cat, glossary) == []


def test_split_dataset_stratified_deterministic():
    examples = [sd.Example(f"q{i}", "answer", f"SELECT {i}", "", "fam")
                for i in range(100)]
    train, val = sd.split_dataset(examples, seed=42)
    assert len(train) + len(val) == 100 and 0 < len(val) <= 20
    train2, val2 = sd.split_dataset(examples, seed=42)
    assert [e.question for e in val] == [e.question for e in val2]
    small = examples[:3]
    train, val = sd.split_dataset(small)
    assert len(train) == 3 and val == []  # tiny groups stay in train


def test_dataset_stats_and_example_json():
    ex = sd.Example("q?", "clarify", None, "vague", "clarify")
    assert json.loads(ex.assistant_json())["confidence"] == 0.4
    stats = sd.dataset_stats([ex], [{"messages": []}])
    assert stats["rows"] == 1 and stats["by_intent"] == {"clarify": 1}
    assert stats["unique_questions"] == 1


def test_generate_dataset_end_to_end_tmp():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        out = Path(tmp) / "training"
        stats = sd.generate_dataset(db, str(out), seed=42)
        assert stats["execution_filter"]["kept"] > 100
        assert stats["train"]["rows"] > 0 and stats["dpo_pairs"] > 0
        for name in ("synth_train.jsonl", "synth_val.jsonl",
                     "synth_dpo.jsonl", "synth_stats.json"):
            assert (out / name).exists(), name
        first = json.loads((out / "synth_train.jsonl").read_text().splitlines()[0])
        assert first["messages"][0]["role"] == "system"
        # deterministic for a given seed
        stats2 = sd.generate_dataset(db, str(Path(tmp) / "t2"), seed=42)
        assert stats2["train"]["rows"] == stats["train"]["rows"]

def test_generate_candidates_parameterised_by_any_catalog():
    """Hospital catalog: same families, only hospital words, valid SQL."""
    from ocientai.domain.catalog import Catalog, Column, Join, Table
    patients = Table("patients", row_count=100, columns=[
        Column("patient_id", "INTEGER", is_primary_key=True,
               min_value=1, max_value=100),
        Column("ward", "TEXT", distinct_count=2,
               distinct_values=["ICU", "General"])])
    admissions = Table("admissions", row_count=500, columns=[
        Column("admission_id", "INTEGER", is_primary_key=True),
        Column("patient_id", "INTEGER", min_value=1, max_value=100),
        Column("admitted_at", "TEXT", min_value="2026-01-01",
               max_value="2026-12-01"),
        Column("diagnosis", "TEXT", distinct_count=2,
               distinct_values=["Fever", "Fracture"]),
        Column("bed_days", "INTEGER", min_value=1, max_value=14),
        Column("bill_amount", "REAL", min_value=100.0, max_value=9000.0)])
    catalog = Catalog(tables=[patients, admissions], joins=[
        Join("admissions", "patient_id", "patients", "patient_id",
             "inferred")])
    candidates = sd.generate_candidates(catalog, random.Random(1))
    assert len(candidates) > 50
    assert len({c.family for c in candidates}) >= 8
    text = " ".join(c.question.lower() + " " + (c.sql or "").lower()
                    for c in candidates)
    for business in ("revenue", "customer", "orders", "product", "sales"):
        assert business not in text, business
    assert "bed days" in text and "ward" in text
    from ocientai.services.guardrails import validate_sql
    for cand in candidates:
        if cand.sql:
            validate_sql(cand.sql)


if __name__ == "__main__":
    run_tests(globals())
