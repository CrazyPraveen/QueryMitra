"""Score eval/questions_100.jsonl against OcientAI (local mock or live API).

Usage:
  python3 eval/run_questions_100.py            # local, mock provider
  python3 eval/run_questions_100.py --live https://ocientai.onrender.com

Scoring per case: unwanted must not produce/execute SQL; data/fewshot
must return rows equal to gold_sql rows (order-insensitive, float-tolerant,
extra leading label columns tolerated) with no scary warnings
(PII-masked / output-guardrail alarms). Prints pass rate by category.
"""
import argparse
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

SCARY = ("PII masked", "output guardrail removed")


def _norm(rows):
    def cell(v):
        try:
            return round(float(v), 2)
        except (TypeError, ValueError):
            return str(v)
    return sorted(tuple(cell(v) for v in row) for row in rows)


def _rows_match(got, want):
    got, want = _norm(got), _norm(want)
    if got == want:
        return True
    if len(got) != len(want) or not want:
        return False
    # tolerate extra leading label columns / different column order tail
    return all(g[-len(w):] == w for g, w in zip(got, want))


def score(cases, ask, gold_rows, workers=1):
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda c: score([c], ask, gold_rows)[0], cases))
    results = []
    for case in cases:
        try:
            out = ask(case["question"])
        except Exception as exc:  # a crash is a failed case, not a dead run
            results.append({**case, "ok": False, "clean": False,
                            "reason": f"ask raised {type(exc).__name__}: {exc}",
                            "warnings": [], "answer": ""})
            continue
        warnings = out.get("warnings") or []
        clean = not any(s in w for w in warnings for s in SCARY)
        if case["expect"] == "no_sql":
            ok = not out.get("sql") and not out.get("rows")
            reason = "" if ok else f"produced sql={out.get('sql')!r}"
        else:
            want = gold_rows(case["gold_sql"])
            got = out.get("rows") or []
            # sql_only answers carry no rows; verify by executing their SQL
            if not got and out.get("sql"):
                try:
                    got = gold_rows(out["sql"])
                except Exception:
                    got = []
            ok = bool(out.get("sql")) and _rows_match(got, want)
            reason = "" if ok else f"sql={out.get('sql')!r} rows={got[:2]} want={want[:2]}"
        results.append({**case, "ok": bool(ok and clean), "clean": clean,
                        "reason": reason, "warnings": warnings,
                        "answer": (out.get("answer") or "")[:120]})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", default="", help="base URL of live API")
    args = parser.parse_args()
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_100.jsonl").read_text().splitlines() if line]
    if args.live:
        from _oa_helpers import make_app
        with tempfile.TemporaryDirectory() as tmp:
            app = make_app(tmp, run_all=True)
            gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
            def ask(question):
                import time as _time
                last = None
                for attempt in range(4):
                    try:
                        req = urllib.request.Request(
                            args.live.rstrip("/") + "/api/chat",
                            data=json.dumps({"question": question}).encode(),
                            headers={"Content-Type": "application/json"})
                        with urllib.request.urlopen(req, timeout=120) as resp:
                            return json.loads(resp.read())
                    except Exception as exc:  # spin-down / rate limit: retry
                        last = exc
                        _time.sleep(3 * (attempt + 1))
                return {"answer": f"live request failed: {last}", "warnings": []}
            results = score(cases, ask, gold, workers=4)
    else:
        from _oa_helpers import make_app
        with tempfile.TemporaryDirectory() as tmp:
            app = make_app(tmp, run_all=True)
            gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
            results = score(cases, app.engine.ask, gold)
    for cat in ("unwanted", "data", "fewshot"):
        subset = [r for r in results if r["category"] == cat]
        passed = sum(r["ok"] for r in subset)
        print(f"{cat}: {passed}/{len(subset)}")
    total = sum(r["ok"] for r in results)
    print(f"TOTAL: {total}/{len(results)}")
    for r in results:
        if not r["ok"]:
            print(f"FAIL [{r['category']}] {r['question']} :: {r['reason']} "
                  f"warnings={r['warnings']} answer={r['answer']}")
    return 0 if total == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
