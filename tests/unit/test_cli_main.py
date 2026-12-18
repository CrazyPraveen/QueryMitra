"""CLI main() in-process (subprocess coverage lives in integration tests)."""
import contextlib, io, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, env, raises, run_tests
from ocientai.cli import build_parser, main


def _run(tmp, *args):
    config = Path(tmp) / "app.toml"
    if not config.exists():
        text = (ROOT / "config" / "app.toml").read_text()
        text = text.replace("data/model-versions",
                            str(Path(tmp) / "model-versions"))
        config.write_text(text)
    out = io.StringIO()
    with env(OA_LLM_PROVIDER="mock",
             OA_STORE_PATH=str(Path(tmp) / "store.db"),
             OA_DB_ADAPTER=None, OA_API_KEY=None):
        with contextlib.redirect_stdout(out):
            main(["--config", str(config), *args])
    return out.getvalue()


def test_parser_commands_and_defaults():
    parser = build_parser()
    args = parser.parse_args(["ask", "--db", "x.db", "how many?"])
    assert args.command == "ask" and args.question == "how many?"
    args = parser.parse_args(["refresh", "column", "orders", "status"])
    assert (args.scope, args.table, args.column) == ("column", "orders",
                                                     "status")
    args = parser.parse_args(["run", "all"])
    assert args.kind == "all"
    with raises(SystemExit):
        with contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["refresh", "bogus", "orders"])


def test_main_journey_and_reporting_commands():
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "sample.db")
        assert "sample db:" in _run(tmp, "init-sample", "--db", db)
        summary = json.loads(_run(tmp, "run-all", "--db", db))
        assert summary["tables"] == 5
        answer = json.loads(_run(tmp, "ask", "--db", db,
                                 "how many customers are there?"))
        assert answer["rows"] == [[200]]
        assert json.loads(_run(tmp, "run", "metadata", "--db", db)) == \
            {"tables": 5}
        refreshed = json.loads(_run(tmp, "refresh", "table", "orders",
                                    "--db", db))
        assert refreshed["row_count"] == 2000
        assert "OcientAI digest" in _run(tmp, "digest", "--db", db)
        assert json.loads(_run(tmp, "saved-questions", "--db", db)) == []
        analytics = json.loads(_run(tmp, "question-analytics", "--db", db))
        assert analytics["total"] >= 1
        assert "semantic_model:" in _run(tmp, "osi-export", "--db", db)
        assert isinstance(json.loads(_run(tmp, "hard-examples", "--db", db)),
                          list)
        mined = json.loads(_run(tmp, "mine-history", "--db", db))
        assert mined["enabled"] is True
        assert json.loads(_run(tmp, "history-queue", "--db", db)) == []
        canary = json.loads(_run(tmp, "canary", "--db", db, "--rollback"))
        assert "rollback" in canary
        anomalies = json.loads(_run(tmp, "watch-anomalies", "--db", db,
                                    "--update-baseline"))
        assert anomalies["enabled"] is True
        drift = json.loads(_run(tmp, "drift", "--db", db))
        assert drift["drift"]["changed"] is False
        report = json.loads(_run(tmp, "eval", "--db", db))
        assert report["total"] >= 11
        eval_report = json.loads(_run(tmp, "eval-report", "--db", db))
        assert eval_report["total_runs"] >= 1
        status = json.loads(_run(tmp, "model-status", "--db", db))
        assert status["versions"] == []
        rolled = json.loads(_run(tmp, "model-rollback", "--db", db))
        assert rolled["rolled_back"] is False


def test_main_export_and_synth_commands():
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "sample.db")
        _run(tmp, "init-sample", "--db", db)
        _run(tmp, "run-all", "--db", db)
        sft = json.loads(_run(tmp, "export-sft", "--db", db,
                              "--out", str(Path(tmp) / "sft.jsonl")))
        assert sft["rows"] >= 5
        dpo = json.loads(_run(tmp, "export-dpo", "--db", db,
                              "--out", str(Path(tmp) / "dpo.jsonl")))
        assert dpo["rows"] == 0
        synth = json.loads(_run(tmp, "gen-synth", "--db", db,
                                "--out-dir", str(Path(tmp) / "synth")))
        assert synth["train"]["rows"] > 0


if __name__ == "__main__":
    run_tests(globals())
