import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.config import load_config
from querymitra.domain.catalog import Catalog, Column, GlossaryTerm, Table
from querymitra.services import audit
from querymitra.services.store import Store

ROOT = Path(__file__).parents[1]


def catalog():
    return Catalog(tables=[
        Table("customers", row_count=200, columns=[
            Column("id", is_primary_key=True, distinct_count=200),
            Column("city", distinct_count=6, null_pct=0,
                   distinct_values=["Chennai", "Madurai"],
                   sample_values=["Chennai", "Chennai", "Madurai"])]),
        Table("orders", row_count=1030, columns=[
            Column("id", is_primary_key=True, distinct_count=1030),
            Column("status", distinct_count=4, null_pct=0,
                   sample_values=["delivered", "pending"]),
            Column("total_amount", distinct_count=900, null_pct=0,
                   sample_values=[100, 200, 300, 400])])])


def test_output_guardrail():
    rows = [["web", 412], ["mobile", 356]]
    assert audit.verify_narration_numbers(["web leads with 412"], rows)["ok"]
    bad = audit.verify_narration_numbers(["revenue was 99999"], rows)
    assert not bad["ok"] and bad["invented_numbers"]


def test_column_access_and_sensitive():
    cfg = load_config(ROOT / "config" / "app.toml")
    object.__setattr__(cfg, "future",
                       {**(cfg.future or {}),
                        "role_deny_columns": {"analyst": ["customers.email"]}})
    assert not audit.column_access_check(
        "SELECT email FROM customers", "analyst", cfg)["ok"]
    assert audit.column_access_check(
        "SELECT city FROM customers", "analyst", cfg)["ok"]
    hit = audit.detect_sensitive_literals("my password=hunter2 revenue?")
    assert hit["found"] and "hunter2" not in hit["redacted_question"]


def test_glossary_conflicts_and_osi_roundtrip():
    glossary = [GlossaryTerm("sales", "", ["revenue"], "orders.total_amount"),
                GlossaryTerm("income", "", ["revenue"], "invoices.amount")]
    conflicts = audit.synonym_conflicts(glossary)
    assert conflicts and conflicts[0]["word"] == "revenue"
    yaml_text = audit.export_osi_yaml(
        catalog(), glossary,
        [{"name": "revenue", "expression": "SUM(orders.total_amount)"}])
    parsed = audit.import_osi_yaml(yaml_text)
    assert {d["name"] for d in parsed["datasets"]} == {"customers", "orders"}
    assert parsed["metrics"][0]["expression"] == "SUM(orders.total_amount)"
    assert parsed["glossary"][0]["synonyms"] == ["revenue"]


def test_profiling_stats():
    table = catalog().tables[0]
    result = audit.enrich_profile(table)
    city = table.column("city")
    assert city.entropy > 0 and city.cardinality_ratio == 0.03
    assert result["quality_score"] is not None
    assert table.freshness["row_count"] == 200
    hist = audit.histogram([1, 2, 3, 4, 100], buckets=5)
    assert sum(h["count"] for h in hist) == 5


def test_hierarchical_retrieval_and_recall():
    cat = catalog()
    linked = audit.hierarchical_link("orders by status", cat, [])
    assert "orders" in linked["tables"] and linked["columns"]["orders"]
    recall = audit.retrieval_recall_at_k(
        [{"question": "orders by status", "gold_tables": ["orders"]},
         {"question": "customers by city", "gold_tables": ["customers"]}],
        cat, [])
    assert recall["recall@8"] == 1.0


def test_hard_examples_dpo_decontamination_digest_saved():
    store = Store(":memory:")
    store.add_history("bad q", "answer", "SELECT nope", "err",
                      outcome="error")
    hard = audit.mine_hard_examples(store)
    assert hard and hard[0]["question"] == "bad q"
    pair = audit.edit_to_dpo("q", "SELECT a", "SELECT b")
    assert pair["chosen"] == "SELECT b" and pair["rejected"] == "SELECT a"
    assert audit.edit_to_dpo("q", "SELECT a", "SELECT a") is None
    leak = audit.decontamination_check(["how many customers?"],
                                       ["how many customers?"])
    assert not leak["ok"]
    saved = store.save_question("rev", "revenue by status", "SELECT ...")
    assert store.saved_questions()[0]["id"] == saved["id"]
    digest = audit.report_digest(store)
    assert "QueryMitra digest" in digest["digest_markdown"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("audit tests passed")
