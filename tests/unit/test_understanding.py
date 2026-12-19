"""General question-understanding layer: parse -> scope -> compose.

Covers the reported failure (weekly histogram, last 10 months), the
100 combinatorial paraphrase eval, scope-from-understanding, typo/
Tanglish handling, and LLM-understanding validation.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "eval"))

from _oa_helpers import make_app  # noqa: E402
from ocientai.services import scope as scope_svc  # noqa: E402
from ocientai.services import understanding as U  # noqa: E402
from run_questions_100 import score  # noqa: E402


def test_exact_weekly_histogram_question():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask(
            "Show histogram for orders placed last 10 months "
            "in interval of week bases")
        assert out["sql"] and "weekday 0" in out["sql"], out
        assert "-10 months" in out["sql"]
        assert out["rows"], out
        parsed = out["understanding"]
        assert parsed["operation"] == "histogram"
        assert parsed["granularity"] == "week"
        assert parsed["time_range"] == {"kind": "last", "amount": 10,
                                        "unit": "months"}


def test_understanding_eval_100():
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_understanding.jsonl")
             .read_text().splitlines() if line]
    assert len(cases) == 100
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(cases, app.engine.ask, gold)
        failures = [r for r in results if not r["ok"]]
        assert not failures, failures[:5]


def test_scope_from_understanding():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        catalog, glossary = app.store.load_catalog(), app.store.load_glossary()
        metrics = app.store.load_metrics()
        # paraphrase + typo still in scope; no catalog link is out
        assert scope_svc.classify(
            "revenu by chanel please", catalog, glossary,
            metrics)["scope"] == "in_scope"
        assert scope_svc.classify(
            "will it rain in Chennai tomorrow?", catalog, glossary,
            metrics)["scope"] == "out_of_scope"
        assert scope_svc.classify(
            "tell me a joke about customers", catalog, glossary,
            metrics)["scope"] == "out_of_scope"
        assert scope_svc.classify(
            "delete all orders", catalog, glossary,
            metrics)["scope"] == "out_of_scope"


def test_validate_llm_understanding():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        catalog = app.store.load_catalog()
        checked = U.validate_understanding(
            {"operation": "sum", "entity_table": "orders",
             "measure_table": "orders", "measure_column": "total_amount",
             "dimension_table": "nope", "dimension_column": "ghost",
             "filters": [{"table": "orders", "column": "status",
                          "op": "=", "value": "completed"},
                         {"table": "x", "column": "y", "value": 1}],
             "time_range": {"kind": "last", "amount": 10, "unit": "months"},
             "granularity": "week", "limit": 5}, catalog)
        assert checked["understanding"]["measure_column"] == "total_amount"
        assert "dimension_table=nope" in checked["dropped"]
        assert len(checked["understanding"]["filters"]) == 1
        assert not checked["valid"]
