"""Scenario matrix regression: composed negation/group/top (100),
combinatorial scenarios (1013, sampled in unit run; full via
eval/run_questions_scenarios.py), and a completely different
hospital+education schema proving zero sample-schema assumptions."""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, make_config, run_tests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import score  # noqa: E402


def _load(name):
    return [json.loads(line) for line in
            (ROOT / "eval" / name).read_text().splitlines() if line]


def test_exact_praveen_question():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask(
            "Get me a customer and its sum of customers. all customers "
            "should be unique values. club up them and list out top 10. "
            "Places must not be in chennai and bangalore.")
        assert "NOT IN ('Chennai', 'Bengaluru')" in out["sql"], out["sql"]
        assert "GROUP BY city" in out["sql"]
        assert all(r[0] not in ("Chennai", "Bengaluru")
                   for r in out["rows"])


def test_composed_eval_100():
    cases = _load("questions_composed.jsonl")
    assert len(cases) == 100
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(cases, app.engine.ask, gold)
    failures = [(r["question"], r["reason"]) for r in results
                if not r["ok"]]
    assert not failures, failures[:5]


def test_scenarios_eval_sampled():
    cases = _load("questions_scenarios.jsonl")
    assert len(cases) >= 1000
    sampled = cases[::7]  # full 1013 via eval runner
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(sampled, app.engine.ask, gold)
    failures = [(r["question"], r["reason"]) for r in results
                if not r["ok"]]
    assert not failures, failures[:5]


def test_new_db_hospital_education():
    from run_newdb import build_cases, context_checks, \
        create_hospital_education_db
    from ocientai.api.server import App
    with tempfile.TemporaryDirectory() as tmp:
        db = create_hospital_education_db(str(Path(tmp) / "new.db"))
        app = App(make_config(tmp), db, adapter_name="sqlite")
        app.run("all")
        tables = {t.name for t in app.store.load_catalog().tables}
        assert not tables & {"customers", "orders", "products",
                             "events", "order_items"}
        cases = build_cases()
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(cases, app.engine.ask, gold)
        failures = [(r["question"], r["reason"]) for r in results
                    if not r["ok"]]
        assert not failures, failures[:5]
        for name, ok, sql in context_checks(app):
            assert ok, (name, sql)


def test_synth_generic_new_schema():
    from run_newdb import create_hospital_education_db
    from ocientai.services.synthdata import generate_dataset
    with tempfile.TemporaryDirectory() as tmp:
        db = create_hospital_education_db(str(Path(tmp) / "new.db"))
        stats = generate_dataset(db, str(Path(tmp) / "training"))
        train = (Path(tmp) / "training" /
                 "synth_train.jsonl").read_text()
        dpo = (Path(tmp) / "training" / "synth_dpo.jsonl").read_text()
        assert stats["dpo_pairs"] > 0
        assert "ward" in train and "icu" in train
        assert "NOT IN" in dpo  # negation-inversion hard negatives


if __name__ == "__main__":
    run_tests(globals())
