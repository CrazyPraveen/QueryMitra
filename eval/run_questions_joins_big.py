"""Score eval/questions_joins_big.jsonl: hard joins + big questions.

Usage:
  python3 eval/run_questions_joins_big.py            # local, mock provider
  python3 eval/run_questions_joins_big.py --live https://ocientai.onrender.com

Each case carries gold SQL executed against the sample DB; generated
SQL results must match row-for-row (order-insensitive, float-tolerant)
with no scary warnings. Prints pass rate by category (join/big).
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

from run_questions_100 import score  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", default="", help="base URL of live API")
    args = parser.parse_args()
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_joins_big.jsonl")
             .read_text().splitlines() if line]
    from _oa_helpers import make_app
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]  # noqa: E731
        if args.live:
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
                    except Exception as exc:
                        last = exc
                        _time.sleep(3 * (attempt + 1))
                return {"answer": f"live request failed: {last}", "warnings": []}
            results = score(cases, ask, gold, workers=4)
        else:
            results = score(cases, app.engine.ask, gold)
    for cat in ("join", "big"):
        subset = [r for r in results if r["category"] == cat]
        print(f"{cat}: {sum(r['ok'] for r in subset)}/{len(subset)}")
    total = sum(r["ok"] for r in results)
    print(f"TOTAL: {total}/{len(results)}")
    for r in results:
        if not r["ok"]:
            print(f"FAIL [{r['category']}] {r['question']} :: {r['reason']} "
                  f"warnings={r['warnings']} answer={r['answer']}")
    return 0 if total == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
