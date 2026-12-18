import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests, sample_catalog
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services import scope

CAT = sample_catalog()
GLOSSARY = [GlossaryTerm("revenue", "money", synonyms=["sales"],
                         maps_to="SUM(orders.total_amount)")]
METRICS = [{"name": "revenue", "expression": "SUM(orders.total_amount)",
            "definition": "total sales", "synonyms": ["income"]}]


def _classify(q, **kw):
    return scope.classify(q, CAT, GLOSSARY, METRICS, **kw)


def test_greetings_never_reach_db():
    for q in ("hi", "Hello!", "hey", "vanakkam", "namaste", "good morning",
              "thanks", "thank you", "bye", "ok", "great"):
        r = _classify(q)
        assert r["scope"] == "greeting" and r["answer"], q
        assert "customers" in r["answer"]  # capabilities listed


def test_out_of_scope_topics_redirected():
    for q in ("what is the weather today?", "show me the latest news headlines",
              "what is the capital of France?", "tell me a joke",
              "write a python function to sort a list",
              "should i buy a house, advice please"):
        r = _classify(q)
        assert r["scope"] == "out_of_scope", (q, r)
        assert "didn't run any query" in r["answer"]


def test_in_scope_data_questions():
    for q in ("how many customers are there?", "total revenue by status",
              "orders by channel", "customers in Chennai",
              "what tables do you have?", "describe the schema",
              "list tables", "show glossary"):
        r = _classify(q)
        assert r["scope"] == "in_scope" and r["answer"] == "", (q, r)


def test_ambiguous_vague_questions_ask_to_clarify():
    for q in ("show me data", "details", "something", "info please"):
        r = _classify(q)
        assert r["scope"] in ("ambiguous", "out_of_scope"), (q, r)
        assert r["answer"]
    # data-like words but zero catalog relevance -> ambiguous, not a guess
    r = _classify("count frobnicate zanzibar")
    assert r["scope"] == "ambiguous", r


def test_relevance_scoring():
    assert scope.relevance("customers", CAT) == 1.0
    assert scope.relevance("customer", CAT) > 0  # singular/plural tolerant
    assert scope.relevance("zzqqxx frobnicate", CAT) == 0.0
    assert scope.relevance("", CAT) == 0.0
    assert scope.relevance("Chennai", CAT) == 1.0  # distinct values count
    assert scope.relevance("revenue", CAT, GLOSSARY, METRICS) == 1.0
    partial = scope.relevance("customers frobnicate", CAT)
    assert 0 < partial < 1


def test_classify_without_catalog_still_safe():
    assert scope.classify("hello", None)["scope"] == "greeting"
    r = scope.classify("weather today?", None)
    assert r["scope"] == "out_of_scope"
    r = scope.classify("how many customers?", None)
    assert r["scope"] in ("ambiguous", "out_of_scope") and r["answer"]


def test_threshold_is_respected():
    # very high threshold: even relevant questions need data words
    r = _classify("customers", threshold=0.99)
    assert r["scope"] in ("in_scope", "ambiguous")
    r = _classify("how many customers are there?", threshold=0.0)
    assert r["scope"] == "in_scope"


if __name__ == "__main__":
    run_tests(globals())
