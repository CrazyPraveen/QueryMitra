"""Score eval/questions_understanding.jsonl (100 combinatorial paraphrases).

Usage: python3 eval/run_questions_understanding.py [--live URL]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import score  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", default="")
    args = parser.parse_args()
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_understanding.jsonl")
             .read_text().splitlines() if line]
    from _oa_helpers import make_app
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        if args.live:
            import time as _time
            import urllib.request

            def ask(question):
                last = None
                for attempt in range(4):
                    try:
                        req = urllib.request.Request(
                            args.live.rstrip("/") + "/api/chat",
                            data=json.dumps({"question": question}).encode(),
                            headers={"Content-Type": "application/json"})
                        with urllib.request.urlopen(req, timeout=120) as resp:
                            return json.loads(resp.read())
                    except Exception as exc:
                        last = exc
                        _time.sleep(3 * (attempt + 1))
                return {"answer": f"live request failed: {last}",
                        "warnings": []}
            results = score(cases, ask, gold, workers=4)
        else:
            results = score(cases, app.engine.ask, gold)
    cats = sorted({r["category"] for r in results})
    for cat in cats:
        subset = [r for r in results if r["category"] == cat]
        print(f"{cat}: {sum(r['ok'] for r in subset)}/{len(subset)}")
    total = sum(r["ok"] for r in results)
    print(f"TOTAL: {total}/{len(results)}")
    for r in results:
        if not r["ok"]:
            print(f"FAIL [{r['category']}] {r['question']} :: {r['reason']} "
                  f"answer={r['answer']}")
    return 0 if total == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
