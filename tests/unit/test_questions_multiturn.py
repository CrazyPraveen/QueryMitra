"""Regression: eval/questions_multiturn.jsonl (100 sequences) at 100/100,
plus the exact reported bugs: top-N dimension+pie chart, and the
"Break this down by a dimension" chip after a bare aggregate.
UI must send a stable session_id or follow-ups have no context."""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_multiturn import score  # noqa: E402


def test_questions_multiturn_all_pass():
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_multiturn.jsonl")
             .read_text().splitlines() if line]
    assert len(cases) == 100
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]

        def ask_session(turns, session):
            out = {}
            for q in turns:
                out = app.engine.ask(q, session_id=session)
            return out

        results = score(cases, ask_session, gold)
    failures = [(r["category"], r["turns"], r["reason"])
                for r in results if not r["ok"]]
    assert not failures, failures


def test_reported_top5_cities_pie_and_chip_followup():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask(
            "Top 5 cities and customers count in it. "
            "give as graph pie chart", session_id="bug-1")
        assert "GROUP BY city" in out["sql"], out["sql"]
        assert "LIMIT 5" in out["sql"], out["sql"]
        assert out["chart"]["chart_type"] == "pie", out["chart"]
        assert len(out["rows"]) == 5
        follow = app.engine.ask("Break this down by a dimension",
                                session_id="bug-1")
        assert follow["followup"] is True
        assert follow["sql"] and "GROUP BY" in follow["sql"], follow


def test_ui_sends_session_id():
    for rel in ("src/ocientai/static/index.html", "index.html",
                "docs/index.html"):
        html = (ROOT / rel).read_text()
        assert "session_id:SESSION_ID" in html, rel
        assert "oa-session" in html, rel


if __name__ == "__main__":
    run_tests(globals())
