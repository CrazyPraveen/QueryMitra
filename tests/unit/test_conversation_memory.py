"""Conversation memory: follow-up vs new-question decision, deep
2-10 turn chains, one-word / suggestion-chip / sentence follow-ups,
slot inheritance vs reset, ambiguous clarify, grounded explain.

Catalog-derived on the sample schema; no held-out question is added
to any few-shot bank.
"""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.services import planner


def _chain(app, turns, session="s1"):
    return [app.engine.ask(q, session_id=session) for q in turns]


def test_deep_chain_inherits_and_replaces_slots():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        outs = _chain(app, [
            "customers by city",          # 1 base
            "only retail",                # 2 filter
            "pie",                        # 3 one-word chart
            "sort ascending",             # 4 sort
            "top 2",                      # 5 limit
            "Can you show that only for wholesale please?",  # 6 sentence
            "exclude Mumbai",             # 7 exclude replaces nothing else
            "by segment",                 # 8 dimension switch
            "why",                        # 9 explain, anchor unchanged
            "remove filters",             # 10 still anchored
        ])
        sql = [o.get("sql") or "" for o in outs]
        assert "segment = 'retail'" in sql[1], sql[1]
        assert outs[2]["chart"]["chart_type"] == "pie", outs[2]
        assert "segment = 'retail'" in sql[2], sql[2]  # inherited
        assert "ORDER BY count ASC" in sql[3], sql[3]
        assert "LIMIT 2" in sql[4], sql[4]
        assert "segment = 'wholesale'" in sql[5], sql[5]
        assert "retail" not in sql[5], sql[5]          # replaced
        assert "city != 'Mumbai'" in sql[6], sql[6]
        assert "segment = 'wholesale'" in sql[6], sql[6]
        assert "GROUP BY segment" in sql[7], sql[7]
        assert outs[8]["intent"] == "explain", outs[8]
        assert "wholesale" not in sql[9] and "Mumbai" not in sql[9], sql[9]
        for out in outs[1:]:
            assert out["conversation_decision"]["decision"] == "followup", out


def test_new_question_resets_slots_mid_chain():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        outs = _chain(app, [
            "customers by city",
            "only retail",
            "Now show total amount by channel",   # complete: reset
            "only app",                            # inherits new anchor
            "new question: how many customers are there?",
        ])
        assert outs[2]["conversation_decision"]["decision"] == "new", outs[2]
        assert "retail" not in (outs[2]["sql"] or ""), outs[2]["sql"]
        assert "channel = 'app'" in (outs[3]["sql"] or ""), outs[3]["sql"]
        assert outs[4]["conversation_decision"]["decision"] == "new", outs[4]


def test_suggestion_chip_and_one_word_and_ambiguous():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        first = app.engine.ask("customers by city", session_id="s1")
        chips = first.get("followups") or []
        assert chips, first
        # every offered chip must round-trip as a follow-up
        for chip in chips:
            out = app.engine.ask(chip, session_id="s1")
            assert out["conversation_decision"]["decision"] == "followup", \
                (chip, out)
            assert out.get("sql"), (chip, out)
        # bare dimension word switches grouping
        out = app.engine.ask("segment", session_id="s1")
        assert "GROUP BY segment" in (out.get("sql") or ""), out
        # short ungrounded turn clarifies instead of guessing
        out = app.engine.ask("banana", session_id="s1")
        assert out["intent"] == "clarify", out
        assert out["conversation_decision"]["decision"] == "ambiguous", out
        assert not out.get("sql"), out


def test_compound_sentence_edits_apply_both():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        outs = _chain(app, [
            "customers by segment",
            "only retail and chart it as pie",
            "by city, only wholesale",
        ])
        assert "segment = 'retail'" in outs[1]["sql"], outs[1]["sql"]
        assert outs[1]["chart"]["chart_type"] == "pie", outs[1]
        assert "GROUP BY city" in outs[2]["sql"], outs[2]["sql"]
        assert "segment = 'wholesale'" in outs[2]["sql"], outs[2]["sql"]


def test_prompt_context_carries_decision():
    history = [{"question": "customers by city",
                "sql": "SELECT city, COUNT(*) AS count FROM customers "
                       "GROUP BY city",
                "answer": "6 rows",
                "state": {"slots": {"filters": []}}}]
    follow = planner.conversation_prompt(
        {"decision": "followup", "kind": "constraint",
         "reason": "transform cue", "question": "only retail"}, history)
    assert "FOLLOW-UP" in follow and "Inherit" in follow, follow
    assert "customers by city" in follow, follow
    new = planner.conversation_prompt(
        {"decision": "new", "kind": "", "reason": "standalone",
         "question": "orders by status"}, history)
    assert "NEW QUESTION" in new and "reset" in new.lower(), new


def test_metadata_reset_and_bare_table_are_new():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        outs = _chain(app, ["customers by city", "only retail",
                            "show tables", "tables", "schema",
                            "reset", "customers?"])
        for out in outs[2:5]:
            assert out["intent"] == "metadata_question", out
            assert out["conversation_decision"]["decision"] == "new", out
        assert "Context cleared" in outs[5]["answer"], outs[5]
        assert outs[6]["conversation_decision"]["decision"] == "new", outs[6]
        assert outs[6].get("sql"), outs[6]


def test_wrapped_ranked_remove_breakdown_value_replace():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        outs = _chain(app, ["customers by city", "only retail", "pie",
                            "top 3", "sort ascending", "wholesale",
                            "remove segment filter",
                            "break down by segment"])
        sql = [o.get("sql") or "" for o in outs]
        assert "segment = 'wholesale'" in sql[5], sql[5]
        assert "retail" not in sql[5] and " IN " not in sql[5], sql[5]
        assert "segment =" not in sql[6], sql[6]
        assert "GROUP BY segment" in sql[7], sql[7]
        # applied chip never re-offered
        assert "Only wholesale" not in (outs[5].get("followups") or [])


def test_granularity_entity_new_then_weekly_instead():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        outs = _chain(app, ["orders by status", "monthly orders",
                            "weekly instead"])
        assert outs[1]["conversation_decision"]["decision"] == "new", outs[1]
        assert "GROUP BY" in outs[1]["sql"], outs[1]["sql"]
        assert outs[2]["conversation_decision"]["decision"] == "followup"
        assert "weekday" in outs[2]["sql"], outs[2]["sql"]


if __name__ == "__main__":
    run_tests(globals())
