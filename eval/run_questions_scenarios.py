"""Score eval/questions_scenarios.jsonl: 100 normal-user ambiguous-word
phrasings (total/top/best/latest/how much/per/difference/active/duplicate/
null/summary...). Gold rows row-for-row; clarify cases must produce no SQL.
Usage: python3 eval/run_questions_scenarios.py [--live URL]"""
import argparse, json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import score  # noqa: E402

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--live", default="")
    args = parser.parse_args()
    cases = [json.loads(l) for l in (ROOT/"eval"/"questions_scenarios.jsonl").read_text().splitlines() if l]
    from _oa_helpers import make_app
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        if args.live:
            import time as _t, urllib.request
            def ask(q):
                last=None
                for attempt in range(4):
                    try:
                        req=urllib.request.Request(args.live.rstrip("/")+"/api/chat",data=json.dumps({"question":q}).encode(),headers={"Content-Type":"application/json"})
                        with urllib.request.urlopen(req,timeout=120) as r: return json.loads(r.read())
                    except Exception as e: last=e; _t.sleep(3*(attempt+1))
                return {"answer":f"live failed: {last}","warnings":[]}
            results=score(cases,ask,gold,workers=4)
        else:
            results=score(cases,app.engine.ask,gold)
    for cat in sorted({r["category"] for r in results}):
        sub=[r for r in results if r["category"]==cat]
        print(f"{cat}: {sum(r['ok'] for r in sub)}/{len(sub)}")
    print(f"TOTAL: {sum(r['ok'] for r in results)}/{len(results)}")
    for r in results:
        if not r["ok"]: print(f"FAIL [{r['category']}] {r['question']} :: {r['reason']} answer={r['answer']}")
    return 0 if all(r["ok"] for r in results) else 1
if __name__=="__main__": raise SystemExit(main())
