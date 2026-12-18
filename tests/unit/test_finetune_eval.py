import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.services import eval as eval_svc
from ocientai.services import finetune
from ocientai.services.store import Store


def _store(tmp):
    store = Store(str(Path(tmp) / "s.db"))
    store.add_example("how many customers?", "SELECT COUNT(*) FROM customers")
    store.add_example("orders by status",
                      "SELECT status, COUNT(*) FROM orders GROUP BY status")
    return store


def test_export_sft_dataset_shape():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        out = str(Path(tmp) / "nested" / "sft.jsonl")
        assert finetune.export_sft_dataset(store, out) == 2
        rows = [json.loads(l) for l in Path(out).read_text().splitlines()]
        assert [m["role"] for m in rows[0]["messages"]] == [
            "system", "user", "assistant"]
        assert "how many customers?" in rows[0]["messages"][1]["content"]
        assistant = json.loads(rows[0]["messages"][2]["content"])
        assert assistant["sql"].startswith("SELECT COUNT")
        assert assistant["confidence"] == 0.95
        stats = finetune.dataset_stats(out)
        assert stats["rows"] == 2 and stats["approx_tokens"] > 0


def test_export_dpo_only_from_contrasting_feedback():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        out = str(Path(tmp) / "dpo.jsonl")
        assert finetune.export_dpo_dataset(store, out) == 0  # no feedback yet
        store.add_feedback("q?", "SELECT good", 1)
        assert finetune.export_dpo_dataset(store, out) == 0  # no negative
        store.add_feedback("q?", "SELECT bad", -1)
        store.add_feedback("same?", "SELECT same", 1)
        store.add_feedback("same?", "SELECT same", -1)  # identical: skipped
        assert finetune.export_dpo_dataset(store, out) == 1
        row = json.loads(Path(out).read_text().splitlines()[0])
        assert "SELECT good" in row["chosen"][0]["content"]
        assert "SELECT bad" in row["rejected"][0]["content"]
        assert row["prompt"][0]["role"] == "system"


def test_golden_set_and_grow_golden():
    assert len(eval_svc.GOLDEN) == 11
    assert all(set(g) == {"question", "gold_sql"} for g in eval_svc.GOLDEN)
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        grown = eval_svc.grow_golden(store)
        questions = [g["question"] for g in grown]
        # "orders by status" is already golden; only the other is learned
        assert len(grown) == len(eval_svc.GOLDEN) + 1
        assert "how many customers?" in questions
        assert "orders by status" in questions
        # duplicate of a golden question is not re-added
        store.add_example("how many customers are there?",
                          "SELECT COUNT(*) FROM customers")
        grown = eval_svc.grow_golden(store)
        assert questions.count("orders by status") == 1
        assert [g["question"] for g in grown].count(
            "how many customers are there?") == 1


def test_run_eval_scores_and_records():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        report = eval_svc.run_eval(app, golden=eval_svc.GOLDEN[:3])
        assert report["total"] == 3 and report["passed"] >= 2
        assert 0 <= report["execution_accuracy"] <= 1
        assert all("latency_ms" in r for r in report["results"])
        assert app.store.eval_history()  # recorded for regression tracking
        # a deliberately wrong gold query scores as incorrect, not a crash
        wrong = eval_svc.run_eval(app, golden=[
            {"question": "how many customers are there?",
             "gold_sql": "SELECT 999999"}])
        assert wrong["passed"] == 0
        broken = eval_svc.run_eval(app, golden=[
            {"question": "how many customers are there?",
             "gold_sql": "SELECT * FROM nope_table"}])
        assert broken["passed"] == 0 and "error" in broken["results"][0]


def test_regression_report_deltas():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        assert eval_svc.regression_report(store) == {"models": {},
                                                     "total_runs": 0}
        store.record_eval("m1", {"execution_accuracy": 0.9, "passed": 9,
                                 "total": 10, "results": []})
        store.record_eval("m1", {"execution_accuracy": 0.8, "passed": 8,
                                 "total": 10, "results": []})
        store.record_eval("m2", {"execution_accuracy": 0.95, "passed": 19,
                                 "total": 20, "results": []})
        report = eval_svc.regression_report(store)
        assert report["total_runs"] == 3
        assert report["models"]["m1"]["regression"] is True
        assert report["models"]["m1"]["delta_vs_previous"] == -0.1
        assert report["models"]["m2"]["delta_vs_previous"] is None
        assert report["models"]["m2"]["regression"] is False


if __name__ == "__main__":
    run_tests(globals())
