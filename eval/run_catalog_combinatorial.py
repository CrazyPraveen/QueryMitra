"""Score catalog-generated combinatorial cases on sample + new schema.

Cases are generated from each catalog at run time (see
gen_catalog_combinatorial.py) -- thousands of table x dimension x
filter x measure x wording combinations with gold SQL, on the sample
schema and on a completely different hospital+education schema.

Usage: python3 eval/run_catalog_combinatorial.py [--sample-only]
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "eval"))
from gen_catalog_combinatorial import generate_cases  # noqa: E402
from run_questions_100 import score  # noqa: E402


def score_app(app, cases):
    """Rows cases via gold SQL; metadata cases must name the tables."""
    gold = lambda sql: app.adapter.execute_readonly(sql, 10000, 30)[1]

    def ask(question):
        out = app.engine.ask(question)
        # UI row cap truncates grouped answers at 1000 rows; score the
        # generated SQL itself (executed in full) in that case
        if out.get("sql") and len(out.get("rows") or []) >= 1000:
            try:
                out = {**out, "rows": gold(out["sql"])}
            except Exception:
                pass
        return out

    rows_cases = [c for c in cases if c["expect"] == "rows"]
    results = score(rows_cases, ask, gold)
    table_names = [t.name for t in app.store.load_catalog().tables]
    for case in cases:
        if case["expect"] != "metadata":
            continue
        out = app.engine.ask(case["question"])
        answer = (out.get("answer") or "").lower()
        ok = all(name in answer for name in table_names) \
            and not out.get("sql")
        results.append({**case, "ok": ok, "clean": True,
                        "reason": "" if ok else f"answer={answer[:120]!r}",
                        "warnings": [], "answer": answer[:120]})
    return results


def run(label, app):
    catalog = app.store.load_catalog()
    cases = generate_cases(catalog)
    results = score_app(app, cases)
    print(f"== {label}: {len(cases)} generated cases")
    for cat in sorted({r["category"] for r in results}):
        subset = [r for r in results if r["category"] == cat]
        print(f"  {cat}: {sum(r['ok'] for r in subset)}/{len(subset)}")
    total = sum(r["ok"] for r in results)
    print(f"  TOTAL: {total}/{len(results)}")
    for r in results:
        if not r["ok"]:
            print(f"  FAIL [{r['category']}] {r['question']} :: "
                  f"{r['reason']}")
    return total, len(results)


def main():
    from _oa_helpers import make_app, make_config
    grand_ok = grand_total = 0
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        ok, total = run("sample schema", app)
        grand_ok, grand_total = grand_ok + ok, grand_total + total
    if "--sample-only" not in sys.argv:
        from run_newdb import create_hospital_education_db
        from ocientai.api.server import App
        with tempfile.TemporaryDirectory() as tmp:
            db = create_hospital_education_db(str(Path(tmp) / "new.db"))
            app = App(make_config(tmp), db, adapter_name="sqlite")
            app.run("all")
            ok, total = run("hospital+education schema", app)
            grand_ok, grand_total = grand_ok + ok, grand_total + total
    print(f"GRAND TOTAL: {grand_ok}/{grand_total}")
    return 0 if grand_ok == grand_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
