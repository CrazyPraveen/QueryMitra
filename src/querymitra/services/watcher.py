"""Proactive anomaly watcher: compute key metrics live, compare with the
stored baseline, persist alert entries on deviation. Run via CLI
(`querymitra watch-anomalies`), API (`POST /api/anomaly-check`) or cron."""
import json

from querymitra.services import future


def metric_values(adapter, store, config) -> dict:
    """Evaluate each semantic metric's canonical expression live.
    Expression forms: 'SUM(orders.total_amount)' or 'COUNT(*)'. Table is
    inferred from the qualified column; COUNT(*) uses the first catalog table
    named in the metric payload or is skipped if unknown."""
    catalog = store.load_catalog()
    values = {}
    for metric in store.load_metrics():
        expr = metric.get("expression", "")
        table = metric.get("table", "")
        if not table and "." in expr:
            table = expr.split("(", 1)[-1].split(".")[0].strip()
        if not table and catalog and catalog.tables:
            continue
        sql_expr = expr.replace(f"{table}.", "") if table else expr
        try:
            _cols, rows = adapter.execute_readonly(
                f"SELECT {sql_expr} AS value FROM {table}", 1,
                config.query_timeout_seconds)
            if rows and isinstance(rows[0][0], (int, float)):
                values[metric["name"]] = float(rows[0][0])
        except Exception:
            continue
    return values


def check_anomalies(adapter, store, config, *, update_baseline=False) -> dict:
    if not config.future_flag("anomaly_watcher", True):
        return {"enabled": False, "alerts": []}
    current = metric_values(adapter, store, config)
    raw = store.get_preference("metric_baseline", "{}")
    baseline = json.loads(raw) if isinstance(raw, str) else {}
    threshold = float(config.future_flag("anomaly_threshold_pct", 25.0))
    alerts = future.check_metric_anomalies(current, baseline, threshold)
    for alert in alerts:
        store.add_alert(alert)
    if update_baseline or not baseline:
        store.set_preference("metric_baseline", json.dumps(current))
    return {"enabled": True, "current": current, "baseline": baseline,
            "threshold_pct": threshold, "alerts": alerts,
            "baseline_updated": bool(update_baseline or not baseline)}
