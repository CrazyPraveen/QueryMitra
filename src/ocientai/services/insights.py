"""Layer 5+6: result insight narrator + chart recommender.

Insights are computed only from returned rows (never invented numbers):
top share, spread, trend direction, anomalies (z-score), concentration.
"""
import math
import statistics


def _numeric(rows, idx):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[idx]))
        except (TypeError, ValueError, IndexError):
            return None
    return vals


def narrate(columns: list[str], rows: list, intent: str = "answer") -> dict:
    insights, followups = [], []
    if not rows or len(columns) < 2:
        if rows and len(columns) == 1:
            followups.append("Break this down by a dimension")
        return {"insights": insights, "followups": followups}
    vals = _numeric(rows, 1)
    if vals is None:
        return {"insights": insights, "followups": ["Show counts by " + columns[0]]}
    total = sum(vals)
    top_label, top_val = rows[0][0], vals[0]
    if total:
        insights.append(f"{top_label} leads with {top_val:,.2f} "
                        f"({top_val / total * 100:.1f}% of the total {total:,.2f}).")
    if len(vals) >= 3:
        mean, stdev = statistics.mean(vals), statistics.pstdev(vals)
        if stdev:
            outliers = [(rows[i][0], v) for i, v in enumerate(vals)
                        if abs(v - mean) / stdev > 1.8]
            for label, v in outliers[:2]:
                insights.append(f"Anomaly: {label} = {v:,.2f} is far from the "
                                f"average {mean:,.2f}.")
        # trend if first column looks temporal/ordered numeric
        first_half = statistics.mean(vals[:len(vals) // 2])
        second_half = statistics.mean(vals[len(vals) // 2:])
        if first_half and abs(second_half - first_half) / abs(first_half) > 0.15:
            direction = "rising" if second_half > first_half else "falling"
            insights.append(f"Trend is {direction}: later values average "
                            f"{second_half:,.2f} vs {first_half:,.2f} earlier.")
        if total and sum(sorted(vals, reverse=True)[:3]) / total > 0.8 and len(vals) > 4:
            insights.append("Concentrated: top 3 account for over 80% of the total.")
    followups = [f"Only {top_label}", f"Compare {columns[0]} with previous period",
                 f"Chart {columns[1]} by {columns[0]}"]
    return {"insights": insights[:3], "followups": followups}


def recommend_chart(columns: list[str], rows: list, intent: str = "answer",
                    question: str = "") -> dict | None:
    """Pick chart type from data shape + intent; None when a table is better."""
    if len(columns) < 2 or not rows:
        return None
    q = question.lower()
    if intent not in ("chart", "compare") and not any(
            w in q for w in ("chart", "graph", "plot", "trend", "share",
                             "breakdown", "histogram", "distribution", "spread")):
        return None
    # Histogram shape (bucket_idx, bucket_start, bucket_end, count):
    # bars are count per bucket, never bucket_start as the measure.
    lowered = [c.lower() for c in columns]
    if "count" in lowered and any("bucket" in c for c in lowered):
        y_idx = lowered.index("count")
        x_col = "bucket_start" if "bucket_start" in lowered else "bucket"
        return {"chart_type": "bar", "x": x_col, "y": columns[y_idx],
                "title": f"count by {x_col}"}
    vals = _numeric(rows, 1)
    if vals is None:
        return None
    first = columns[0].lower()
    temporal = any(w in first for w in ("date", "time", "month", "day", "year", "ts", "week"))
    if temporal or "trend" in q:
        chart_type = "line"
    elif len(rows) <= 6 and all(v >= 0 for v in vals) and \
            any(w in q for w in ("share", "proportion", "percentage", "split")):
        chart_type = "pie"
    elif len(rows) > 30:
        chart_type = "line"  # dense series reads better as line
    else:
        chart_type = "bar"
    return {"chart_type": chart_type, "x": columns[0], "y": columns[1],
            "title": f"{columns[1]} by {columns[0]}"}
