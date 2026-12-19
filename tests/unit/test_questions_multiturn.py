"""Regression: eval/questions_multiturn.jsonl (160 sequences) at 160/160,
plus the exact reported bugs: top-N dimension+pie chart, the
"Break this down by a dimension" chip after a bare aggregate, and
"Show retail alone" value-only follow-up. Forecast/trend insights
must never appear on categorical breakdowns.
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
    assert len(cases) == 160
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


def test_reported_show_retail_alone_and_no_categorical_forecast():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask(
            "Top 5 cities and customers count in it. "
            "give as graph pie chart", session_id="bug-2")
        # categorical pie: no forecast, no decline/trend narration
        assert not (out.get("forecast") or {}).get("forecast"), out
        joined = " ".join(out.get("insights") or []).lower()
        assert "decline" not in joined and "trend" not in joined, joined
        app.engine.ask("Break this down by a dimension",
                       session_id="bug-2")
        follow = app.engine.ask("Show retail alone", session_id="bug-2")
        assert follow["followup"] is True
        assert "segment = 'retail'" in follow["sql"], follow["sql"]
        assert follow["rows"] == [["retail", 68]], follow["rows"]
        # unknown value clarifies, never silently unfiltered
        unknown = app.engine.ask("Show Atlantis alone",
                                 session_id="bug-2")
        assert unknown["intent"] == "clarify" and not unknown["sql"]
        # time series keeps its forecast
        monthly = app.engine.ask("Revenue by month", session_id="bug-3")
        assert (monthly.get("forecast") or {}).get("forecast"), monthly


def test_ui_sends_session_id():
    for rel in ("src/ocientai/static/index.html", "index.html",
                "docs/index.html"):
        html = (ROOT / rel).read_text()
        assert "session_id:SESSION_ID" in html, rel
        assert "oa-session" in html, rel


if __name__ == "__main__":
    run_tests(globals())
