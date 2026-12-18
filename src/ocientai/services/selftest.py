"""One-command selftest: test suite + demo + eval, clear pass/fail summary.

Zero installs: runs each tests/test_*.py, tests/unit/test_*.py and
tests/integration/test_*.py with the current interpreter.
Optional coverage summary when the `coverage` package is available.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _run(cmd, env, cwd):
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd)
    return {"ok": proc.returncode == 0, "seconds": round(time.time() - started, 1),
            "output": (proc.stdout + proc.stderr).strip()}


def run_selftest(root: str | Path = ".") -> dict:
    root = Path(root).resolve()
    env = {**os.environ, "PYTHONPATH": str(root / "src"),
           "OA_LLM_PROVIDER": "mock"}
    results = {"tests": [], "demo": None, "eval": None, "coverage": None}
    test_files = (sorted((root / "tests").glob("test_*.py"))
                  + sorted((root / "tests" / "unit").glob("test_*.py"))
                  + sorted((root / "tests" / "integration").glob("test_*.py")))
    for test_file in test_files:
        label = test_file.relative_to(root).as_posix()
        r = _run([sys.executable, str(test_file)], env, root)
        results["tests"].append({"file": label, **r})
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {label}  ({r['seconds']}s)")
        if not r["ok"]:
            print(r["output"][-3000:])
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "sample.db")
        env["OA_STORE_PATH"] = str(Path(tmp) / "store.db")
        demo = _run([sys.executable, "-m", "ocientai.cli", "init-sample",
                     "--db", db], env, root)
        demo2 = _run([sys.executable, "-m", "ocientai.cli", "run-all",
                      "--db", db], env, root)
        demo3 = _run([sys.executable, "-m", "ocientai.cli", "ask", "--db", db,
                      "how many customers are there?"], env, root)
        results["demo"] = {"ok": all(d["ok"] for d in (demo, demo2, demo3)),
                           "answer": demo3["output"][-500:]}
        print(f"{'PASS' if results['demo']['ok'] else 'FAIL'}  demo (sample DB + Run All + ask)")
        ev = _run([sys.executable, "-m", "ocientai.cli", "eval", "--db", db],
                  env, root)
        results["eval"] = {"ok": ev["ok"], "output": ev["output"][-500:]}
        print(f"{'PASS' if ev['ok'] else 'FAIL'}  eval (golden questions)")
    try:
        import coverage  # optional
        results["coverage"] = f"coverage {coverage.__version__} available: " \
                              "run `make coverage` for a line-coverage report"
    except ImportError:
        results["coverage"] = "coverage package not installed (optional): " \
                              "pip install coverage && make coverage"
    passed = sum(1 for t in results["tests"] if t["ok"])
    total = len(results["tests"])
    ok = passed == total and results["demo"]["ok"] and results["eval"]["ok"]
    results["summary"] = {"ok": ok, "tests_passed": passed, "tests_total": total}
    print(f"\n{'✅ SELFTEST PASSED' if ok else '❌ SELFTEST FAILED'}: "
          f"{passed}/{total} test files, demo "
          f"{'ok' if results['demo']['ok'] else 'FAILED'}, eval "
          f"{'ok' if results['eval']['ok'] else 'FAILED'}")
    print(results["coverage"])
    return results
