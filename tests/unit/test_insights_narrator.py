import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests
from ocientai.services import insights


def test_narrate_leader_share_and_followups():
    rows = [["completed", 80], ["pending", 15], ["cancelled", 5]]
    out = insights.narrate(["status", "total"], rows)
    assert any("completed leads" in i and "80.0%" in i for i in out["insights"])
    assert out["followups"] and "Only completed" in out["followups"]
    assert len(out["insights"]) <= 5


def test_narrate_trend_anomaly_concentration():
    rising = [[f"2026-{m:02d}", v] for m, v in
              enumerate([10, 11, 12, 30, 32, 34], start=1)]
    out = insights.narrate(["month", "revenue"], rising)
    assert any("rising" in i for i in out["insights"])
    falling = [[i, v] for i, v in enumerate([100, 90, 80, 20, 15, 10])]
    out = insights.narrate(["period", "value"], falling)
    assert any("falling" in i for i in out["insights"])
    spiky = [["a", 10], ["b", 11], ["c", 10], ["d", 12], ["e", 200]]
    out = insights.narrate(["label", "value"], spiky)
    assert any("Anomaly" in i for i in out["insights"]) or \
        any("Concentrated" in i for i in out["insights"])


def test_narrate_degenerate_inputs_never_invent():
    empty = insights.narrate(["a", "b"], [])
    assert empty["insights"] and empty["followups"]  # empty guidance
    out = insights.narrate(["total"], [[42]])
    assert out["insights"] == [] and out["followups"]
    out = insights.narrate(["name", "city"], [["a", "Chennai"], ["b", "Mumbai"]])
    assert out["insights"] == [] and "counts by name" in out["followups"][0]
    out = insights.narrate(["status", "total"], [["x", 0], ["y", 0]])
    assert not any("%" in i for i in out["insights"])  # no share claim


def test_recommend_chart_types():
    rows = [["app", 10], ["web", 20], ["store", 5]]
    chart = insights.recommend_chart(["channel", "total"], rows, "chart",
                                     "chart orders by channel")
    assert chart == {"chart_type": "bar", "x": "channel", "y": "total",
                     "series": ["total"], "series_column": None,
                     "title": "total by channel"}
    # two label columns + measure: y is the measure, never a label
    multi = insights.recommend_chart(
        ["segment", "day_type", "count"],
        [["retail", "weekday", 5], ["retail", "weekend", 3]],
        "chart", "chart it")
    assert multi["y"] == "count" and multi["series"] == ["count"], multi
    assert multi["series_column"] == "day_type", multi
    line = insights.recommend_chart(
        ["month", "revenue"], [["2026-01", 1], ["2026-02", 2]], "chart",
        "revenue trend")
    assert line["chart_type"] == "line"
    pie = insights.recommend_chart(["channel", "total"], rows, "chart",
                                   "share of orders by channel")
    assert pie["chart_type"] == "pie"
    dense = insights.recommend_chart(["idx", "v"], [[i, i] for i in range(40)],
                                     "chart", "chart it")
    assert dense["chart_type"] == "line"


def test_recommend_chart_none_when_table_better():
    assert insights.recommend_chart(["a"], [[1]], "chart", "chart") is None
    assert insights.recommend_chart(["a", "b"], [], "chart", "chart") is None
    assert insights.recommend_chart(["a", "b"], [["x", "y"]], "chart",
                                    "chart") is None  # non-numeric y
    # plain answer intent without chart words -> no chart forced
    assert insights.recommend_chart(["a", "b"], [["x", 1]], "answer",
                                    "how many") is None
    # compare intent does chart
    assert insights.recommend_chart(["a", "b"], [["x", 1], ["y", 2]],
                                    "compare", "compare a and b") is not None


def test_no_forecast_or_trend_on_categorical():
    cities = [["Coimbatore", 37], ["Delhi", 36], ["Hyderabad", 34],
              ["Chennai", 33], ["Mumbai", 30]]
    assert not insights.is_temporal_series(["city", "count"], cities)
    joined = " ".join(
        insights.narrate(["city", "count"], cities)["insights"]).lower()
    for word in ("decline", "growth of", "trend", "next period"):
        assert word not in joined, joined
    months = [["2026-01", 10], ["2026-02", 20], ["2026-03", 30],
              ["2026-04", 40]]
    assert insights.is_temporal_series(["period", "count"], months)
    assert insights.is_temporal_series(["month", "count"],
                                       [[1, 10], [2, 20], [3, 30]])
    # unordered period labels are not a series either
    assert not insights.is_temporal_series(
        ["period", "count"],
        [["2026-03", 1], ["2026-01", 2], ["2026-02", 3]])

def test_followups_domain_neutral_and_temporal_gated():
    categorical = insights.narrate(
        ["ward", "count"], [["ICU", 10], ["General", 5]])
    assert "Only ICU" in categorical["followups"]
    assert not any("previous period" in f
                   for f in categorical["followups"])
    temporal = insights.narrate(
        ["month", "count"], [["2026-01", 10], ["2026-02", 20]])
    assert any("previous period" in f for f in temporal["followups"])
    joined = " ".join(categorical["followups"] + temporal["followups"])
    for business in ("revenue", "customer", "order", "sales"):
        assert business not in joined.lower()


if __name__ == "__main__":
    run_tests(globals())
