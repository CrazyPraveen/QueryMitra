"""CLI commands via subprocess (mock LLM, temp DB/store/config)."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, run_tests


class _Cli:
    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.db = str(self.tmp / "sample.db")
        # temp config: registry + store under tmp so nothing writes to repo
        text = (ROOT / "config" / "app.toml").read_text()
        text = text.replace("data/model-versions",
                            str(self.tmp / "model-versions"))
        self.config = str(self.tmp / "app.toml")
        Path(self.config).write_text(text)
        self.env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
                    "OA_LLM_PROVIDER": "mock",
                    "OA_STORE_PATH": str(self.tmp / "store.db")}
        for var in ("OA_DB_ADAPTER", "OA_API_KEY", "OA_DB_DSN"):
            self.env.pop(var, None)

    def run(self, *args, expect_ok=True):
        proc = subprocess.run(
            [sys.executable, "-m", "ocientai.cli",
             "--config", self.config, *args],
            capture_output=True, text=True, env=self.env, cwd=ROOT,
            timeout=180)
        if expect_ok:
            assert proc.returncode == 0, \
                f"{args} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc

    def json(self, *args):
        return json.loads(self.run(*args).stdout)


def test_cli_core_journey():
    with tempfile.TemporaryDirectory() as tmp:
        cli = _Cli(tmp)
        out = cli.run("init-sample", "--db", cli.db).stdout
        assert "sample db:" in out
        summary = cli.json("run-all", "--db", cli.db)
        assert summary["tables"] == 5 and summary["examples"] >= 5
        answer = cli.json("ask", "--db", cli.db, "how many customers are there?")
        assert answer["rows"] == [[200]]
        greeting = cli.json("ask", "--db", cli.db, "hello")
        assert greeting["scope"] == "greeting"
        run_kind = cli.json("run", "metadata", "--db", cli.db)
        assert run_kind == {"tables": 5}
        refreshed = cli.json("refresh", "column", "orders", "status",
                             "--db", cli.db)
        assert refreshed["distinct_count"] == 4
        refreshed = cli.json("refresh", "values", "customers", "city",
                             "--db", cli.db)
        assert "Chennai" in refreshed["values"]["city"]
        refreshed = cli.json("refresh", "table", "orders", "--db", cli.db)
        assert refreshed["row_count"] == 2000


def test_cli_eval_digest_saved_analytics_model_status():
    with tempfile.TemporaryDirectory() as tmp:
        cli = _Cli(tmp)
        cli.run("init-sample", "--db", cli.db)
        cli.run("run-all", "--db", cli.db)
        cli.run("ask", "--db", cli.db, "how many orders are there?")
        report = cli.json("eval", "--db", cli.db)
        # grown golden = 11 core + seed examples; mock LLM nails the core
        assert report["total"] >= 11 and report["passed"] >= 11
        assert report["execution_accuracy"] >= 0.7
        digest = cli.run("digest", "--db", cli.db).stdout
        assert "OcientAI digest" in digest
        assert cli.json("saved-questions", "--db", cli.db) == []
        analytics = cli.json("question-analytics", "--db", cli.db)
        assert analytics["total"] >= 1
        status = cli.json("model-status", "--db", cli.db)
        assert status["current"] is None and status["versions"] == []
        canary = cli.json("canary", "--db", cli.db, "--session", "abc",
                          "--rollback")
        assert canary["canary"] is False and "canary_percent = 0" in \
            canary["rollback"]
        osi = cli.run("osi-export", "--db", cli.db).stdout
        assert "semantic_model:" in osi
        anomalies = cli.json("watch-anomalies", "--db", cli.db,
                             "--update-baseline")
        assert anomalies["enabled"] is True
        drift = cli.json("drift", "--db", cli.db)
        assert drift["drift"]["changed"] is False
        mined = cli.json("mine-history", "--db", cli.db)
        assert mined["enabled"] is True
        assert cli.json("history-queue", "--db", cli.db) == []
        assert isinstance(cli.json("hard-examples", "--db", cli.db), list)
        eval_report = cli.json("eval-report", "--db", cli.db)
        assert eval_report["total_runs"] >= 1


def test_cli_export_datasets_and_gen_synth():
    with tempfile.TemporaryDirectory() as tmp:
        cli = _Cli(tmp)
        cli.run("init-sample", "--db", cli.db)
        cli.run("run-all", "--db", cli.db)
        sft = cli.json("export-sft", "--db", cli.db,
                       "--out", str(Path(tmp) / "sft.jsonl"))
        assert sft["rows"] >= 5
        dpo = cli.json("export-dpo", "--db", cli.db,
                       "--out", str(Path(tmp) / "dpo.jsonl"))
        assert dpo["rows"] == 0  # no contrasting feedback yet
        synth = cli.json("gen-synth", "--db", cli.db,
                         "--out-dir", str(Path(tmp) / "synth"))
        assert synth["train"]["rows"] > 0


def test_cli_selftest_subset_on_temp_root():
    """run_selftest against a temp root with one dummy test (subset).

    Running the real `selftest` command here would recurse into this very
    suite, so the subset exercises the same machinery on a tiny root.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tests").mkdir()
        (root / "tests" / "test_dummy.py").write_text(
            "def test_dummy():\n    assert True\n"
            "if __name__ == '__main__':\n    test_dummy()\n    print('ok')\n")
        (root / "config").mkdir()
        shutil.copy(ROOT / "config" / "app.toml", root / "config" / "app.toml")
        try:
            os.symlink(ROOT / "src", root / "src")
        except OSError:
            shutil.copytree(ROOT / "src", root / "src")
        sys.path.insert(0, str(ROOT / "src"))
        from ocientai.services.selftest import run_selftest
        result = run_selftest(root)
        assert result["summary"]["ok"], result["summary"]
        assert result["summary"]["tests_total"] == 1
        assert result["demo"]["ok"] and result["eval"]["ok"]


def test_cli_bad_command_fails():
    with tempfile.TemporaryDirectory() as tmp:
        cli = _Cli(tmp)
        proc = cli.run("no-such-command", expect_ok=False)
        assert proc.returncode != 0


if __name__ == "__main__":
    run_tests(globals())
