import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.services.preflight import (classify_connection_error,
                                        redact, run_preflight)
from ocientai.services.suggestions import build_suggestions

ROOT = Path(__file__).resolve().parents[2]


def test_suggestions_dynamic_from_catalog_and_examples():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = build_suggestions(app.store)
        qs = [s["question"] for s in out["suggestions"]]
        assert qs and out["catalog_tables"] == 5
        assert out["few_shot_examples"] >= 5
        assert any(s["source"].startswith("few_shot")
                   for s in out["suggestions"])
        # every chip mentions a real table/metric, none is generic
        assert not any(s["source"] == "generic"
                       for s in out["suggestions"])


def test_suggestions_generic_fallback_when_empty():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        out = build_suggestions(app.store)
        assert out["suggestions"]
        assert all(s["source"] == "generic" for s in out["suggestions"])
        assert not any("customers" in s["question"]
                       for s in out["suggestions"])


def test_ui_has_no_hardcoded_example_chips():
    for rel in ("src/ocientai/static/index.html", "index.html",
                "docs/index.html"):
        html = (ROOT / rel).read_text()
        assert "EXAMPLES" not in html, rel
        assert "How many customers?" not in html, rel
        assert "/api/suggestions" in html, rel


def test_classify_connection_errors_friendly_and_redacted():
    cases = [
        ("password authentication failed for user x", "auth"),
        ("permission denied for schema sys", "permission"),
        ("connection refused", "network"),
        ("No module named 'pyocient'", "driver_missing"),
        ("set OA_DB_DSN to connect", "missing_dsn"),
        ("database does not exist", "database_missing"),
    ]
    for msg, category in cases:
        err = classify_connection_error(RuntimeError(msg), "ocient")
        assert err["category"] == category, (msg, err)
        assert err["fix"]
    assert "hunter2" not in redact("host=x password=hunter2 user=y")
    assert "hunter2" not in redact("postgres://u:hunter2@host/db")


class _BrokenAdapter:
    name = "ocient"
    dialect = "ansi"

    def execute_readonly(self, *a):
        raise RuntimeError("password authentication failed password=x")

    def fetch_catalog(self):
        raise AssertionError("must not fetch when disconnected")


def test_preflight_broken_connection_never_raises():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        report = run_preflight(_BrokenAdapter(), app.store, app.config)
        assert report["ready_for_questions"] is False
        conn = next(c for c in report["checks"]
                    if c["name"] == "connection")
        assert conn["status"] == "fail" and "auth" in conn["detail"]
        assert "password=x" not in str(report)
        assert report["mock_mode"] is True
        assert report["few_shot"]["seed_per_table"] == 10
        assert report["few_shot"]["retrieved_per_question"] == 8
        assert report["next_steps"]


def test_preflight_healthy_sample_and_api():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        report = app.preflight()
        assert report["ready_for_questions"] is True
        assert report["summary"]["fail"] == 0, report["checks"]
        names = {c["name"] for c in report["checks"]}
        assert {"connection", "schema_discovery", "profiling",
                "few_shot_examples", "history_approval",
                "llm_mode"} <= names
        assert report["few_shot"]["total"] >= 5
        sugg = app.suggestions()
        assert sugg["suggestions"]


if __name__ == "__main__":
    run_tests(globals())
