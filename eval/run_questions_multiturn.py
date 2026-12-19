"""Score eval/questions_multiturn.jsonl: 100 multi-turn sequences.

Turns are asked in one session; the final turn must match gold_sql
rows (order-insensitive), carry followup=True, and match chart_type /
intent when the case sets them. Local mock or --live.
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
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import _rows_match  # noqa: E402


def score(cases, ask_session, gold_rows):
    results = []
    for i, case in enumerate(cases):
        try:
            out = ask_session(case["turns"], f"mt-{i}")
        except Exception as exc:
            results.append({**case, "ok": False,
                            "reason": f"raised {type(exc).__name__}: {exc}"})
            continue
        want = gold_rows(case["gold_sql"])
        got = out.get("rows") or []
        if case.get("intent") == "explain":
            ok = out.get("intent") == "explain" and bool(out.get("answer"))
            reason = "" if ok else f"intent={out.get('intent')}"
        else:
            ok = bool(out.get("sql")) and _rows_match(got, want)
            reason = "" if ok else f"sql={out.get('sql')!r} rows={got[:2]} want={want[:2]}"
        if ok and not out.get("followup"):
            ok, reason = False, "final turn not marked followup"
        if ok and case.get("chart_type"):
            got_chart = (out.get("chart") or {}).get("chart_type")
            if got_chart != case["chart_type"]:
                ok, reason = False, f"chart={got_chart} want {case['chart_type']}"
        results.append({**case, "ok": bool(ok), "reason": reason})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", default="")
    args = parser.parse_args()
    cases = [json.loads(l) for l in
             (ROOT / "eval" / "questions_multiturn.jsonl")
             .read_text().splitlines() if l]
    from _oa_helpers import make_app
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        if args.live:
            def ask_session(turns, session):
                out = {}
                for q in turns:
                    req = urllib.request.Request(
                        args.live.rstrip("/") + "/api/chat",
                        data=json.dumps({"question": q,
                                         "session_id": session}).encode(),
                        headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        out = json.loads(r.read())
                return out
        else:
            def ask_session(turns, session):
                out = {}
                for q in turns:
                    out = app.engine.ask(q, session_id=session)
                return out
        results = score(cases, ask_session, gold)
    cats = sorted({r["category"] for r in results})
    for cat in cats:
        sub = [r for r in results if r["category"] == cat]
        print(f"{cat}: {sum(r['ok'] for r in sub)}/{len(sub)}")
    total = sum(r["ok"] for r in results)
    print(f"TOTAL: {total}/{len(results)}")
    for r in results:
        if not r["ok"]:
            print(f"FAIL [{r['category']}] {r['turns']} :: {r['reason']}")
    return 0 if total == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
