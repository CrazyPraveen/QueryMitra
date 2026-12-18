import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_config, run_tests, sample_catalog
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services import audit
from ocientai.services.store import Store

CAT = sample_catalog()


def test_verify_narration_numbers_catches_invention():
    rows = [["completed", 80], ["pending", 20]]
    ok = audit.verify_narration_numbers(
        ["completed leads with 80 (80.0% of the total 100)"], rows)
    assert ok["ok"], ok
    bad = audit.verify_narration_numbers(["revenue was 123456 last week"], rows)
    assert not bad["ok"] and bad["invented_numbers"] == [123456.0]
    assert audit.verify_narration_numbers([], rows)["checked_texts"] == 0
    assert audit.verify_narration_numbers(["no numbers here"], rows)["ok"]


def test_column_access_deny_and_allow_lists():
    cfg = make_config()
    object.__setattr__(cfg, "future", {**(cfg.future or {}),
        "role_deny_columns": {"analyst": ["customers.email"]},
        "role_allow_columns": {}})
    assert audit.column_access_check("SELECT city FROM customers",
                                     "analyst", cfg)["ok"]
    blocked = audit.column_access_check("SELECT email FROM customers",
                                        "analyst", cfg)
    assert not blocked["ok"] and blocked["blocked"] == ["customers.email"]
    assert not audit.column_access_check("SELECT * FROM customers",
                                         "analyst", cfg)["ok"]
    assert audit.column_access_check("SELECT email FROM customers",
                                     "admin", cfg)["ok"]  # deny is per-role
    object.__setattr__(cfg, "future", {**cfg.future,
        "role_deny_columns": {},
        "role_allow_columns": {"analyst": ["orders.status"]}})
    assert audit.column_access_check("SELECT status FROM orders",
                                     "analyst", cfg)["ok"]
    assert not audit.column_access_check("SELECT city FROM customers",
                                         "analyst", cfg)["ok"]


def test_detect_sensitive_literals():
    clean = audit.detect_sensitive_literals("how many customers in Chennai?")
    assert clean["found"] == [] and clean["action"] == "ok"
    for text, kind in [("my key is sk-1234567890abcdefghij", "api_key"),
                       ("password=hunter2 please", "password"),
                       ("card 4111 1111 1111 1111", "card_number"),
                       ("-----BEGIN RSA PRIVATE KEY-----", "private_key")]:
        found = audit.detect_sensitive_literals(text)
        assert kind in found["found"], (text, found)
        assert "[REDACTED]" in found["redacted_question"]
    assert audit.detect_sensitive_literals("")["found"] == []


def test_synonym_conflicts():
    glossary = [GlossaryTerm("revenue", "a", synonyms=["sales"],
                             maps_to="SUM(orders.total_amount)"),
                GlossaryTerm("turnover", "b", synonyms=["sales"],
                             maps_to="SUM(invoices.amount)"),
                GlossaryTerm("city", "c", synonyms=["location"],
                             maps_to="customers.city")]
    conflicts = audit.synonym_conflicts(glossary)
    assert [c["word"] for c in conflicts] == ["sales"]
    assert len(conflicts[0]["maps_to"]) == 2
    assert audit.synonym_conflicts([]) == []
    metrics = [{"name": "revenue", "expression": "SUM(x.y)", "synonyms": []}]
    conflicts = audit.synonym_conflicts(glossary, metrics)
    assert any(c["word"] == "revenue" for c in conflicts)


def test_osi_yaml_round_trip():
    glossary = [GlossaryTerm("revenue", "money", synonyms=["sales", "income"],
                             maps_to="SUM(orders.total_amount)")]
    metrics = [{"name": "revenue", "expression": "SUM(orders.total_amount)"}]
    yaml_text = audit.export_osi_yaml(CAT, glossary, metrics)
    assert "semantic_model:" in yaml_text and "datasets:" in yaml_text
    parsed = audit.import_osi_yaml(yaml_text)
    assert {d["name"] for d in parsed["datasets"]} == {
        "customers", "orders", "products"}
    assert parsed["metrics"][0]["name"] == "revenue"
    assert parsed["glossary"][0]["term"] == "revenue"
    assert parsed["glossary"][0]["synonyms"] == ["sales", "income"]
    assert audit.import_osi_yaml("") == {"datasets": [], "metrics": [],
                                         "glossary": []}
    assert "datasets:" in audit.export_osi_yaml(None, [], [])


def test_profiling_statistics():
    assert audit.column_entropy([]) == 0.0
    assert audit.column_entropy(["a", "a", "a"]) == 0.0
    assert audit.column_entropy(["a", "b"]) == 1.0
    assert audit.histogram([]) == []
    single = audit.histogram([5, 5, 5])
    assert single == [{"min": 5.0, "max": 5.0, "count": 3}]
    hist = audit.histogram(list(range(100)), buckets=10)
    assert len(hist) == 10 and sum(h["count"] for h in hist) == 100
    table = sample_catalog().table("orders")
    table.row_count = 2000
    for col in table.columns:
        col.distinct_count = 2000 if col.is_primary_key else 10
        col.null_pct = 0.0
        col.sample_values = [1, 2, 3]
    result = audit.enrich_profile(table)
    assert result["table"] == "orders" and result["quality_score"] == 1.0
    assert table.freshness["row_count"] == 2000
    assert table.column("status").cardinality_ratio == round(10 / 2000, 4)


def test_hierarchical_link_and_recall():
    linked = audit.hierarchical_link("customers by city", CAT, [])
    assert linked["tables"][0] == "customers"
    assert "city" in linked["columns"]["customers"]
    recall = audit.retrieval_recall_at_k(
        [{"question": "customers by city", "gold_tables": ["customers"]},
         {"question": "orders by status", "gold_tables": ["orders"]}],
        CAT, [])
    assert recall["cases"] == 2 and recall["recall@8"] == 1.0
    assert recall["recall@1"] >= 0.5


def test_hard_examples_edit_dpo_decontamination():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        store.add_history("bad q", "answer", "SELECT x", "err",
                          scope="in_scope", outcome="error")
        store.add_history("good q", "answer", "SELECT 1", "ok",
                          scope="in_scope", outcome="answered")
        store.queue_active_learning("unsure q", "SELECT 2", 0.3, "low")
        hard = audit.mine_hard_examples(store)
        questions = {h["question"] for h in hard}
        assert "bad q" in questions and "unsure q" in questions
        assert "good q" not in questions
    assert audit.edit_to_dpo("q", "SELECT 1", "SELECT 1") is None
    assert audit.edit_to_dpo("q", "SELECT 1", "") is None
    pair = audit.edit_to_dpo("q", "SELECT 1", "SELECT 2")
    assert pair["chosen"] == "SELECT 2" and pair["rejected"] == "SELECT 1"
    check = audit.decontamination_check(["How many customers?", "other"],
                                        ["how many customers?"])
    assert not check["ok"] and check["leaked"]
    assert audit.decontamination_check(["a"], ["b"])["ok"]


def test_report_digest_markdown():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        store.add_history("how many customers?", "answer", "SELECT 1", "200",
                          scope="in_scope", outcome="answered", latency_ms=12)
        store.add_alert({"metric": "revenue", "current": 1, "baseline": 2,
                         "change_pct": -50, "severity": "high",
                         "message": "revenue dropped"})
        digest = audit.report_digest(store)
        assert "OcientAI digest" in digest["digest_markdown"]
        assert "Questions logged: 1" in digest["digest_markdown"]
        assert "revenue dropped" in digest["digest_markdown"]
        assert digest["analytics"]["total"] == 1


if __name__ == "__main__":
    run_tests(globals())
