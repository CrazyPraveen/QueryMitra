import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_config, run_tests, sample_catalog
from ocientai.services import planner, router

CAT = sample_catalog()


def test_plan_simple_vs_complex():
    simple = planner.plan_question("how many customers", [CAT.table("customers")])
    assert simple["complex"] is False and simple["tables"] == ["customers"]
    assert simple["steps"][-1].startswith("Return one read-only")
    complex_plan = planner.plan_question(
        "compare revenue growth month over month by channel", CAT.tables,
        metrics=[{"name": "revenue"}])
    assert complex_plan["complex"] is True
    joined = "\n".join(complex_plan["steps"])
    assert "Join only needed tables" in joined
    assert "GROUP BY" in joined and "CTE" in joined
    assert "revenue" in joined  # metric reuse step
    assert planner.plan_prompt(complex_plan).startswith("PLAN:\n")


def test_resolve_followup():
    history = [{"question": "revenue by status", "sql": "SELECT ..."}]
    q, is_fu = planner.resolve_followup("only completed", history)
    assert is_fu and q.startswith("revenue by status") and "only completed" in q
    q, is_fu = planner.resolve_followup("now break down by channel", history)
    assert is_fu and q.endswith("by channel")
    q, is_fu = planner.resolve_followup("how many customers?", history)
    assert not is_fu and q == "how many customers?"
    assert planner.resolve_followup("only completed", []) == ("only completed", False)
    assert planner.resolve_followup("only completed", [{"question": ""}])[1] is False


def test_resolve_value_only_followup():
    history = [{"question": "customers by segment",
                "sql": "SELECT segment, COUNT(*) AS count FROM customers "
                       "GROUP BY segment"}]
    for fu in ("Show retail alone", "retail only", "just retail",
               "what about retail", "and retail?", "filter to retail",
               "retail"):
        q, is_fu = planner.resolve_followup(fu, history, catalog=CAT)
        assert is_fu and q.endswith("only retail"), (fu, q)
    # dimension switch still wins when the word is a column, not a value
    q, is_fu = planner.resolve_followup("what about city", history,
                                        catalog=CAT)
    assert is_fu and q.endswith("by city"), q
    # unknown value: not inherited, clarifies instead of unfiltered
    q, is_fu = planner.resolve_followup("Show Atlantis alone", history,
                                        catalog=CAT)
    assert not is_fu and q == "Show Atlantis alone"
    assert planner.followup_kind("Show retail alone") == "value_only"


def test_cache_key_normalisation_and_invalidation():
    a = router.cache_key("How many  Customers?", "sqlite", "analyst", 1)
    b = router.cache_key("how many customers?", "sqlite", "analyst", 1)
    assert a == b and len(a) == 64
    assert a != router.cache_key("how many customers?", "sqlite", "analyst", 2)
    assert a != router.cache_key("how many customers?", "sqlite", "admin", 1)
    assert a != router.cache_key("how many customers?", "ocient", "analyst", 1)
    assert a != router.cache_key("how many orders?", "sqlite", "analyst", 1)


def test_should_escalate_only_when_configured_and_needed():
    cfg = make_config()
    object.__setattr__(cfg, "ai", {**(cfg.ai or {}), "escalation_model": "",
                                   "confidence_threshold": 0.55})
    assert router.should_escalate(0.1, False, cfg) is False  # no model configured
    object.__setattr__(cfg, "ai", {**cfg.ai, "escalation_model": "big:7b"})
    assert router.should_escalate(0.9, True, cfg) is False
    assert router.should_escalate(0.4, True, cfg) is True   # low confidence
    assert router.should_escalate(0.9, False, cfg) is True  # critic failed


def test_make_escalation_llm_mock_and_unconfigured():
    cfg = make_config()  # mock provider in tests
    object.__setattr__(cfg, "ai", {**(cfg.ai or {}),
                                   "escalation_model": "big:7b"})
    assert router.make_escalation_llm(cfg) is None  # mock never escalates
    object.__setattr__(cfg, "ai", {**cfg.ai, "escalation_model": ""})
    assert router.make_escalation_llm(cfg) is None


if __name__ == "__main__":
    run_tests(globals())
