"""Layer 5+6: result insight narrator + chart recommender.

Insights are computed only from returned rows (never invented numbers):
top share, spread, trend direction, anomalies (z-score), concentration.
"""
import statistics


def _numeric(rows, idx):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[idx]))
        except (TypeError, ValueError, IndexError):
            return None
    return vals


def narrate(columns: list[str], rows: list, intent: str = "answer",
            tenant_id: str = "") -> dict:
    from ocientai.services.rules_config import load_rules
    rules = load_rules("narrator", tenant_id)
    th, tpl = rules.get("thresholds", {}), rules.get("templates", {})
    bank = rules.get("bank", {}) or {}
    insights, followups = [], []

    def pick(category, fallback, **fields):
        """Deterministic variant from the 500+ narrator bank."""
        variants = bank.get(category) or [fallback]
        seed = sum(ord(c) for c in str(fields.get("label", category)))
        template = variants[seed % len(variants)]
        try:
            return template.format(**fields)
        except (KeyError, IndexError, ValueError):
            return fallback.format(**fields)

    if not rows:
        if th.get("empty_suggest_filters", True):
            insights.append(pick(
                "empty",
                tpl.get("empty_template", "No matching rows found.")))
        return {"insights": insights,
                "followups": ["Show counts by a dimension",
                              "Remove filters and show again"]}
    if len(columns) < 2:
        if rows and len(columns) == 1:
            followups.append(tpl.get("breakdown_followup",
                                     "Break this down by a dimension"))
        return {"insights": insights, "followups": followups}
    vals = _numeric(rows, 1)
    if vals is None:
        return {"insights": insights, "followups": [
            tpl.get("counts_followup_template",
                    "Show counts by {column}").format(column=columns[0])]}
    total = sum(vals)
    top_label, top_val = rows[0][0], vals[0]
    if total:
        insights.append(tpl.get(
            "top_template",
            "{label} leads with {value} ({share_pct}% of the total {total})."
        ).format(label=top_label, value=f"{top_val:,.2f}",
                 share_pct=f"{top_val / total * 100:.1f}",
                 total=f"{total:,.2f}"))
    if len(vals) >= 3:
        mean, stdev = statistics.mean(vals), statistics.pstdev(vals)
        if stdev:
            outliers = [(rows[i][0], v) for i, v in enumerate(vals)
                        if abs(v - mean) / stdev > float(th.get('anomaly_zscore', 1.8))]
            for label, v in outliers[:2]:
                insights.append(tpl.get(
                    "anomaly_template",
                    "Anomaly: {label} = {value} is far from the average {average}."
                ).format(label=label, value=f"{v:,.2f}",
                         average=f"{mean:,.2f}"))
        # trend if first column looks temporal/ordered numeric
        first_half = statistics.mean(vals[:len(vals) // 2])
        second_half = statistics.mean(vals[len(vals) // 2:])
        if first_half and abs(second_half - first_half) / abs(first_half) > float(th.get('trend_change_ratio', 0.15)):
            direction = "rising" if second_half > first_half else "falling"
            insights.append(tpl.get(
                "trend_template",
                "Trend is {direction}: later values average {later} vs {earlier} earlier."
            ).format(direction=direction, later=f"{second_half:,.2f}",
                     earlier=f"{first_half:,.2f}"))
        top_n = int(th.get("concentration_top_n", 3))
        conc = float(th.get("concentration_ratio", 0.8))
        if total and sum(sorted(vals, reverse=True)[:top_n]) / total > conc and len(vals) > 4:
            insights.append(tpl.get(
                "concentrated_template",
                "Concentrated: top {top_n} account for over {pct}% of the total."
            ).format(top_n=top_n, pct=int(conc * 100)))
    if len(vals) >= 2 and total:
        bottom_i = min(range(len(vals)), key=lambda i: vals[i])
        insights.append(pick(
            "bottom", tpl.get("bottom_template",
                              "{label} is lowest at {value}."),
            label=rows[bottom_i][0], value=f"{vals[bottom_i]:,.2f}",
            share_pct=f"{vals[bottom_i] / total * 100:.1f}",
            total=f"{total:,.2f}"))
        insights.append(pick(
            "spread", tpl.get("spread_template",
                              "Spread: {min_value} to {max_value}."),
            min_value=f"{min(vals):,.2f}", max_value=f"{max(vals):,.2f}",
            range_value=f"{max(vals) - min(vals):,.2f}"))
        if vals[0]:
            pct = (vals[-1] - vals[0]) / abs(vals[0]) * 100
            if abs(pct) >= float(th.get("growth_min_pct", 5.0)):
                cat = "growth" if pct > 0 else "decline"
                insights.append(pick(
                    cat, tpl.get(f"{cat}_template", "{pct}% change."),
                    pct=f"{abs(pct):.1f}"))
        if len(vals) >= 3:
            mean = statistics.mean(vals)
            if mean and statistics.pstdev(vals) / abs(mean) <= \
                    float(th.get("stable_cv_ratio", 0.1)):
                insights.append(pick(
                    "stable", tpl.get("stable_template",
                                      "Stable around {average}."),
                    average=f"{mean:,.2f}"))
            if len(vals) >= int(th.get("forecast_min_points", 3)):
                step = (vals[-1] - vals[0]) / (len(vals) - 1)
                insights.append(pick(
                    "forecast",
                    tpl.get("forecast_template",
                            "Next roughly {value} ({direction})."),
                    value=f"{vals[-1] + step:,.2f}",
                    direction="rising" if step > 0 else
                    "falling" if step < 0 else "flat"))
    followups = [f"Only {top_label}", f"Compare {columns[0]} with previous period",
                 f"Chart {columns[1]} by {columns[0]}",
                 f"Exclude {top_label} and show again",
                 f"Top 5 {columns[0]} by {columns[1]}"]
    return {"insights": insights[:int(th.get("max_insights", 3))], "followups": followups}


def recommend_chart(columns: list[str], rows: list, intent: str = "answer",
                    question: str = "", tenant_id: str = "") -> dict | None:
    """Pick chart type from data shape + intent; None when a table is better."""
    if len(columns) < 2 or not rows:
        return None
    from ocientai.services.rules_config import load_rules
    rules = load_rules("chart", tenant_id).get("recommender", {})
    q = question.lower()
    if intent not in ("chart", "compare") and not any(
            w in q for w in rules.get("trigger_words", [])):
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
    temporal = any(w in first for w in rules.get("temporal_hints", []))
    if any(w in q for w in rules.get("scatter_words", [])) and \
            len(columns) >= 3:
        return {"chart_type": "scatter", "x": columns[1],
                "y": columns[2], "title": f"{columns[2]} vs {columns[1]}"}
    explicit = next((t for t in ("pie", "bar", "line", "area")
                     if any(w in q for w in
                            rules.get(f"explicit_{t}_words", []))), "")
    if explicit:
        chart_type = explicit
    elif any(w in q for w in rules.get("area_words", [])):
        chart_type = "area"
    elif temporal or "trend" in q:
        chart_type = "line"
    elif len(rows) <= int(rules.get('pie_max_rows', 6)) and all(v >= 0 for v in vals) and \
            any(w in q for w in rules.get("pie_words", [])):
        chart_type = "pie"
    elif len(rows) > int(rules.get('dense_line_rows', 30)):
        chart_type = "line"  # dense series reads better as line
    else:
        chart_type = "bar"
    return {"chart_type": chart_type, "x": columns[0], "y": columns[1],
            "title": f"{columns[1]} by {columns[0]}"}
