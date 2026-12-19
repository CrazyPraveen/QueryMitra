"""Catalog-generated combinatorial eval wired into selftest.

Cases are generated from each catalog at run time (table x dimension
x filter x measure x wording, gold SQL) -- no sample-schema names in
the generator. Selftest runs a deterministic sample of the thousands
of generated cases on the sample schema and on a completely different
hospital+education schema (plus an empty table, which must answer 0,
not clarify); the full set runs via
eval/run_catalog_combinatorial.py.
"""
import sqlite3
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, make_config, run_tests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from gen_catalog_combinatorial import generate_cases  # noqa: E402
from run_catalog_combinatorial import score_app  # noqa: E402


def _check(app, step):
    cases = generate_cases(app.store.load_catalog())
    assert len(cases) >= 500, len(cases)
    sampled = cases[::step]
    results = score_app(app, sampled)
    failures = [(r["category"], r["question"], r["reason"])
                for r in results if not r["ok"]]
    assert not failures, failures[:5]
    return len(cases), len(sampled)


def test_slot_defaults_general():
    """The general classes, not the examples: compound table names,
    X by Y join-path grouping, entity+id filters, bare nouns."""
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("tables")
        assert out["intent"] == "metadata_question", out
        assert "order_items" in out["answer"]
        out = app.engine.ask("show orderitems by customers")
        assert "JOIN customers" in out["sql"], out["sql"]
        assert "GROUP BY" in out["sql"] and len(out["rows"]) > 1
        out = app.engine.ask("check customer 8 orderitems and its count")
        assert "order_items" in out["sql"], out["sql"]
        assert "customer_id = 8" in out["sql"], out["sql"]
        out = app.engine.ask("customer 8")
        assert len(out["rows"]) == 1 and out["rows"][0][0] == 8, out


def test_combinatorial_sample_schema():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        total, sampled = _check(app, step=10)
        assert total >= 1000, total
        assert sampled >= 200, sampled


def test_combinatorial_new_schema_with_empty_table():
    from run_newdb import create_hospital_education_db
    from ocientai.api.server import App
    with tempfile.TemporaryDirectory() as tmp:
        db = create_hospital_education_db(str(Path(tmp) / "new.db"))
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE audit_logs (log_id INTEGER PRIMARY "
                     "KEY, action TEXT, actor TEXT)")
        conn.commit()
        conn.close()
        app = App(make_config(tmp), db, adapter_name="sqlite")
        app.run("all")
        tables = {t.name for t in app.store.load_catalog().tables}
        assert not tables & {"customers", "orders", "products",
                             "events", "order_items"}
        # empty table answers 0, never clarifies
        out = app.engine.ask("how many audit logs")
        assert out["rows"] and out["rows"][0][0] == 0, out
        total, sampled = _check(app, step=10)
        assert sampled >= 150, (total, sampled)


if __name__ == "__main__":
    run_tests(globals())
