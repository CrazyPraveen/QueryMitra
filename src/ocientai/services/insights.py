"""Layer 5+6: result insight narrator + chart recommender.

Insights are computed only from returned rows (never invented numbers):
top share, spread, trend direction, anomalies (z-score), concentration.
"""
import re
import statistics
from datetime import date, datetime

_MONTHS = {m: i + 1 for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})


def _period_key(label):
    """Sortable key if a label is a date/period, else None."""
    if isinstance(label, (datetime, date)):
        return (label.year, label.month, label.day)
    text = str(label).strip().lower()
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?"
                     r"(?:[ t]\d{2}:\d{2}(?::\d{2})?)?", text)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 1))
    m = re.fullmatch(r"(\d{4})[- ]?q([1-4])", text) or \
        re.fullmatch(r"q([1-4])[- ](\d{4})", text)
    if m:
        year, quarter = (int(m.group(1)), int(m.group(2))) \
            if len(m.group(1)) == 4 else (int(m.group(2)), int(m.group(1)))
        return (year, (quarter - 1) * 3 + 1, 1)
    m = re.fullmatch(r"(\d{4})[- ]?w(\d{1,2})", text)
    if m:
        return (int(m.group(1)), 1, int(m.group(2)) * 7)
    if text in _MONTHS:
        return (0, _MONTHS[text], 1)
    m = re.fullmatch(r"([a-z]+)[- ](\d{4})", text)
    if m and m.group(1) in _MONTHS:
        return (int(m.group(2)), _MONTHS[m.group(1)], 1)
    if re.fullmatch(r"(19|20)\d{2}", text):
        return (int(text), 1, 1)
    return None


def is_temporal_series(columns: list[str], rows: list,
                       tenant_id: str = "") -> bool:
    """True only for time series: first column hints at time, or every
    label parses as an ordered date/period. Categorical breakdowns
    (city/segment/status sorted by count) are NOT time series, so
    forecast/trend/growth/decline must never be narrated for them."""
    if not columns or len(rows) < 2:
        return False
    from ocientai.services.rules_config import load_rules
    th = load_rules("narrator", tenant_id).get("thresholds", {})
    hints = th.get("temporal_column_hints") or [
        "period", "date", "month", "week", "day", "year", "quarter",
        "time", "ts", "hour"]
    first = str(columns[0]).lower()
    keys = [_period_key(r[0]) for r in rows]
    if all(k is not None for k in keys):
        # ordered (allow one Dec->Jan wrap for bare month names)
        wraps = sum(1 for a, b in zip(keys, keys[1:]) if b < a)
        return wraps == 0 or (wraps == 1
                              and all(k[0] == 0 for k in keys))
    return any(re.search(rf"(^|_){re.escape(h)}($|_)", first)
               or first == h for h in hints)


def _numeric(rows, idx):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[idx]))
        except (TypeError, ValueError, IndexError):
            return None
    return vals


def _narrator_pick(bank, category, fallback, **fields):
    """Deterministic variant from the 500+ narrator bank."""
    variants = bank.get(category) or [fallback]
    seed = sum(ord(c) for c in str(fields.get("label", category)))
    template = variants[seed % len(variants)]
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError):
        return fallback.format(**fields)


def _narrate_empty(th, tpl, bank):
    insights = []
    if th.get("empty_suggest_filters", True):
        insights.append(_narrator_pick(
            bank, "empty",
            tpl.get("empty_template", "No matching rows found.")))
    followups = tpl.get("followup_empty") or [
        "Show counts by a dimension", "Remove filters and show again"]
    return {"insights": insights, "followups": list(followups)}


def _narrate_top(insights, tpl, rows, vals, total):
    top_label, top_val = rows[0][0], vals[0]
    if total:
        insights.append(tpl.get(
            "top_template",
            "{label} leads with {value} ({share_pct}% of the total {total})."
        ).format(label=top_label, value=f"{top_val:,.2f}",
                 share_pct=f"{top_val / total * 100:.1f}",
                 total=f"{total:,.2f}"))


def _narrate_anomalies_trend(insights, th, tpl, rows, vals, temporal):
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
    # trend only for time series, never categorical breakdowns
    first_half = statistics.mean(vals[:len(vals) // 2])
    second_half = statistics.mean(vals[len(vals) // 2:])
    if temporal and first_half and abs(second_half - first_half) / abs(first_half) > float(th.get('trend_change_ratio', 0.15)):
        direction = "rising" if second_half > first_half else "falling"
        insights.append(tpl.get(
            "trend_template",
            "Trend is {direction}: later values average {later} vs {earlier} earlier."
        ).format(direction=direction, later=f"{second_half:,.2f}",
                 earlier=f"{first_half:,.2f}"))


def _narrate_distribution(insights, th, tpl, rows, vals, total, temporal):
    _narrate_anomalies_trend(insights, th, tpl, rows, vals, temporal)
    top_n = int(th.get("concentration_top_n", 3))
    conc = float(th.get("concentration_ratio", 0.8))
    if total and sum(sorted(vals, reverse=True)[:top_n]) / total > conc and len(vals) > 4:
        insights.append(tpl.get(
            "concentrated_template",
            "Concentrated: top {top_n} account for over {pct}% of the total."
        ).format(top_n=top_n, pct=int(conc * 100)))


def _narrate_bottom_spread(insights, tpl, bank, rows, vals, total):
    bottom_i = min(range(len(vals)), key=lambda i: vals[i])
    insights.append(_narrator_pick(
        bank, "bottom", tpl.get("bottom_template",
                                "{label} is lowest at {value}."),
        label=rows[bottom_i][0], value=f"{vals[bottom_i]:,.2f}",
        share_pct=f"{vals[bottom_i] / total * 100:.1f}",
        total=f"{total:,.2f}"))
    insights.append(_narrator_pick(
        bank, "spread", tpl.get("spread_template",
                                "Spread: {min_value} to {max_value}."),
        min_value=f"{min(vals):,.2f}", max_value=f"{max(vals):,.2f}",
        range_value=f"{max(vals) - min(vals):,.2f}"))


def _narrate_growth_stable_forecast(insights, th, tpl, bank, vals,
                                    temporal):
    if temporal and vals[0]:
        pct = (vals[-1] - vals[0]) / abs(vals[0]) * 100
        if abs(pct) >= float(th.get("growth_min_pct", 5.0)):
            cat = "growth" if pct > 0 else "decline"
            insights.append(_narrator_pick(
                bank, cat, tpl.get(f"{cat}_template", "{pct}% change."),
                pct=f"{abs(pct):.1f}"))
    if len(vals) >= 3:
        mean = statistics.mean(vals)
        if mean and statistics.pstdev(vals) / abs(mean) <= \
                float(th.get("stable_cv_ratio", 0.1)):
            insights.append(_narrator_pick(
                bank, "stable", tpl.get("stable_template",
                                        "Stable around {average}."),
                average=f"{mean:,.2f}"))
        if temporal and len(vals) >= int(th.get("forecast_min_points", 3)):
            step = (vals[-1] - vals[0]) / (len(vals) - 1)
            insights.append(_narrator_pick(
                bank, "forecast",
                tpl.get("forecast_template",
                        "Next roughly {value} ({direction})."),
                value=f"{vals[-1] + step:,.2f}",
                direction="rising" if step > 0 else
                "falling" if step < 0 else "flat"))


def narrate(columns: list[str], rows: list, intent: str = "answer",
            tenant_id: str = "") -> dict:
    from ocientai.services.rules_config import load_rules
    rules = load_rules("narrator", tenant_id)
    th, tpl = rules.get("thresholds", {}), rules.get("templates", {})
    bank = rules.get("bank", {}) or {}
    insights, followups = [], []
    if not rows:
        return _narrate_empty(th, tpl, bank)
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
    temporal = is_temporal_series(columns, rows, tenant_id)
    top_label = rows[0][0]
    _narrate_top(insights, tpl, rows, vals, total)
    if len(vals) >= 3:
        _narrate_distribution(insights, th, tpl, rows, vals, total,
                              temporal)
    if len(vals) >= 2 and total:
        _narrate_bottom_spread(insights, tpl, bank, rows, vals, total)
        _narrate_growth_stable_forecast(insights, th, tpl, bank, vals,
                                        temporal)
    # Domain-neutral follow-ups from narrator templates, filled only with
    # result columns/labels; "previous period" only for time series.
    def _followup(key, fallback, **fields):
        try:
            return tpl.get(key, fallback).format(**fields)
        except (KeyError, IndexError, ValueError):
            return fallback.format(**fields)
    followups = [_followup("followup_only_template", "Only {label}",
                           label=top_label)]
    if temporal:
        followups.append(_followup(
            "followup_previous_template",
            "Compare {label_column} with previous period",
            label_column=columns[0]))
    followups += [
        _followup("followup_chart_template",
                  "Chart {value_column} by {label_column}",
                  value_column=columns[1], label_column=columns[0]),
        _followup("followup_exclude_template",
                  "Exclude {label} and show again", label=top_label),
        _followup("followup_top_template",
                  "Top 5 {label_column} by {value_column}",
                  label_column=columns[0], value_column=columns[1])]
    return {"insights": insights[:int(th.get("max_insights", 3))], "followups": followups}


def chart_axes(columns, rows):
    """(x, [y measures], series_column|None) from result shape.

    Two label columns + a measure (segment, day_type, count) chart
    as x=segment, series=day_type, y=count — never y=day_type.
    One label + several measures (payment_type, count, avg_fare)
    keeps every measure as a series."""
    numeric = []
    for i in range(len(columns)):
        vals = [r[i] for r in rows if i < len(r) and r[i] is not None]
        numeric.append(bool(vals) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in vals))
    labels = [i for i in range(len(columns)) if not numeric[i]]
    measures = [i for i in range(len(columns)) if numeric[i]]
    if len(labels) >= 2 and measures:
        return (columns[labels[0]],
                [columns[i] for i in measures], columns[labels[1]])
    if len(columns) >= 3 and len(measures) >= 2:
        ys = [columns[i] for i in measures if i != 0]
        if ys:
            return columns[0], ys, None
    return columns[0], [columns[1]], None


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
    x_col, y_cols, series_col = chart_axes(columns, rows)
    y_idx = columns.index(y_cols[0])
    vals = _numeric(rows, y_idx)
    if vals is None:
        return None
    first = x_col.lower()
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
    return {"chart_type": chart_type, "x": x_col, "y": y_cols[0],
            "series": y_cols, "series_column": series_col,
            "title": f"{', '.join(y_cols)} by {x_col}"}
