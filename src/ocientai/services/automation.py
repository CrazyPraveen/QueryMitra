"""Automations: in-app cron scheduler, alert webhooks, Prometheus metrics.

Scheduler: 5-field cron expressions (minute hour day-of-month month
day-of-week; *, */n, a-b, a,b supported) evaluated once a minute in a
daemon thread, or deterministically via run_due(now) in tests/CLI.
Jobs: nightly run_all / drift / anomaly / digest / retrain_check, all
config-gated under [automation]; results logged to the store and pushed
to a generic webhook (HTTP POST JSON) when configured.
"""
import json
import threading
import urllib.request
from datetime import datetime

from ocientai.core.logging_setup import get_logger
log = get_logger("automation")


# --- cron expressions -------------------------------------------------------
def _field_matches(field: str, value: int, lo: int, hi: int) -> bool:
    for part in field.split(","):
        step = 1
        if "/" in part:
            part, step_s = part.split("/", 1)
            step = int(step_s)
        if part == "*":
            start, end = lo, hi
        elif "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
        else:
            start = end = int(part)
        if start <= value <= end and (value - start) % step == 0:
            return True
    return False


def cron_matches(expr: str, when: datetime) -> bool:
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression needs 5 fields: {expr!r}")
    minute, hour, dom, month, dow = fields
    # cron dow: 0/7 = Sunday .. 6 = Saturday; python weekday(): Mon=0
    cron_dow = (when.weekday() + 1) % 7
    dom_match = _field_matches(dom, when.day, 1, 31)
    dow_match = _field_matches(dow, cron_dow, 0, 7) or (
        cron_dow == 0 and _field_matches(dow, 7, 0, 7))
    # POSIX rule: restricted dom AND dow -> either may match
    day_ok = (dom_match or dow_match) if dom != "*" and dow != "*" \
        else (dom_match and dow_match)
    return (_field_matches(minute, when.minute, 0, 59)
            and _field_matches(hour, when.hour, 0, 23)
            and _field_matches(month, when.month, 1, 12) and day_ok)


class Scheduler:
    def __init__(self, store=None, lock=None, max_retries=2, backoff_seconds=0):
        self.jobs: dict[str, tuple[str, object]] = {}
        self.store = store
        self.lock = lock  # distcache scheduler lock (memory/Redis)
        self.max_retries = max(0, int(max_retries))
        self.backoff_seconds = max(0, float(backoff_seconds))
        self.history: list[dict] = []
        self._last_fired: dict[str, str] = {}
        self._stop = threading.Event()
        self._thread = None

    def add(self, name: str, cron_expr: str, fn) -> None:
        cron_matches(cron_expr, datetime.now())  # validate eagerly
        self.jobs[name] = (cron_expr, fn)

    def run_due(self, now: datetime | None = None) -> list[dict]:
        now = now or datetime.now()
        stamp = now.strftime("%Y-%m-%d %H:%M")
        results = []
        for name, (expr, fn) in self.jobs.items():
            if self._last_fired.get(name) == stamp or not cron_matches(expr, now):
                continue
            self._last_fired[name] = stamp
            handle = self.lock.acquire(f"scheduler:{name}",
                                       ttl_seconds=3600) if self.lock else None
            if self.lock and handle is None:
                results.append({"job": name, "ok": True,
                                "result": "skipped: lock held by another replica"})
                continue
            attempts, last_exc = 0, None
            for attempt in range(self.max_retries + 1):
                attempts += 1
                try:
                    outcome = fn()
                    entry = {"job": name, "ok": True, "result": outcome,
                             "attempts": attempts}
                    results.append(entry); self.history.append(entry)
                    if self.store:
                        self.store.log_run(f"schedule:{name}", "ok",
                                           f"attempts={attempts} {str(outcome)[:450]}")
                    last_exc = None; break
                except Exception as exc:  # retry, then one bad job never kills scheduler
                    last_exc = exc
                    if attempt < self.max_retries and self.backoff_seconds:
                        threading.Event().wait(self.backoff_seconds * (2 ** attempt))
            if last_exc is not None:
                log.exception("scheduled job %s failed", name)
                entry = {"job": name, "ok": False, "error": str(last_exc),
                         "attempts": attempts}
                results.append(entry); self.history.append(entry)
                if self.store:
                    self.store.log_run(f"schedule:{name}", "error",
                                       f"attempts={attempts} {last_exc}"[:500])
            if handle is not None:
                handle.release()
        return results

    def start(self, tick_seconds: float | None = None):
        if tick_seconds is None:
            from ocientai.services.tuning import tune
            tick_seconds = tune("automation", "scheduler_tick_seconds", 20.0)
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()

        def loop():
            while not self._stop.wait(tick_seconds):
                self.run_due()
        self._thread = threading.Thread(target=loop, daemon=True,
                                        name="ocientai-scheduler")
        self._thread.start()
        log.info("scheduler started jobs=%s", sorted(self.jobs))
        return self

    def stop(self):
        self._stop.set()


# --- webhooks ---------------------------------------------------------------
def send_webhook(url: str, payload: dict, timeout: float | None = None, opener=None) -> bool:
    if timeout is None:
        from ocientai.services.tuning import tune
        timeout = tune("automation", "webhook_timeout_seconds", 5.0)
    if not url:
        return False
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload, default=str).encode(),
            headers={"Content-Type": "application/json",
                     "User-Agent": "OcientAI"})
        open_fn = opener or urllib.request.urlopen
        with open_fn(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception as exc:
        log.warning("webhook delivery failed: %s", exc)
        return False


def notify(config, event: str, payload: dict) -> bool:
    settings = getattr(config, "automation", None) or {}
    url = settings.get("webhook_url", "")
    if not url:
        return False
    return send_webhook(url, {"event": event, "source": "ocientai", **payload},
                        timeout=float(settings.get("webhook_timeout_seconds", 5)))


# --- jobs -------------------------------------------------------------------
def retrain_check(app) -> dict:
    """Report whether enough new approved examples exist to justify retrain."""
    settings = app.config.training_loop or {}
    needed = int(settings.get("min_new_examples", 20))
    approved = len([e for e in app.store.examples()
                    if e["source"] in ("feedback", "history", "active_learning")])
    seen = int(app.store.get_preference("retrain_check_examples", "0") or 0)
    new = max(0, approved - seen)
    result = {"approved_examples": approved, "new_since_check": new,
              "min_new_examples": needed, "retrain_recommended": new >= needed}
    if result["retrain_recommended"]:
        notify(app.config, "retrain_recommended", result)
    return result


def build_scheduler(app) -> Scheduler:
    """Wire config [automation] schedules to jobs. Empty schedule = disabled."""
    settings = getattr(app.config, "automation", None) or {}
    from ocientai.services.distcache import make_scheduler_lock
    scheduler = Scheduler(store=app.store,
                          lock=make_scheduler_lock(app.config))

    def run_all():
        result = app.run("all")
        notify(app.config, "run_all_complete", result)
        return result

    def drift():
        from ocientai.services import drift as drift_svc
        result = drift_svc.check_drift(app.adapter, app.store, app.config)
        if result.get("updated"):
            notify(app.config, "schema_drift", {"drift": result["drift"]})
        return result

    def anomaly():
        from ocientai.services.watcher import check_anomalies
        result = check_anomalies(app.adapter, app.store, app.config)
        for alert in result.get("alerts", []):
            notify(app.config, "anomaly_alert", alert)
        return result

    def digest():
        from ocientai.services.audit import report_digest
        result = report_digest(app.store, app.config)
        notify(app.config, "digest", {"digest_markdown": result["digest_markdown"]})
        return {"alerts": len(result["alerts"])}

    def scheduled_answers():
        sent = []
        for item in app.store.scheduled_answers():
            if not item["enabled"] or not cron_matches(item["cron"], datetime.now()):
                continue
            result = app.chat(item["question"])
            payload = {"event": "scheduled_answer", "name": item["name"],
                       "question": item["question"], "answer": result.get("answer"),
                       "channel": item["channel"], "destination": item["destination"]}
            # webhook is delivered directly; email/slack need their configured
            # webhook destination (no credentials are invented here)
            delivered = send_webhook(item["destination"] or settings.get("webhook_url", ""), payload)
            sent.append({"id": item["id"], "delivered": delivered})
        return {"scheduled_answers": sent}
    def agent_digest():
        from ocientai.services.agents import DigestAgent
        return DigestAgent().run(app)

    def agent_anomaly():
        from ocientai.services.agents import AnomalyAgent
        return AnomalyAgent().run(app)

    scheduler.max_retries = int(settings.get("max_retries", 2))
    scheduler.backoff_seconds = float(settings.get("retry_backoff_seconds", 1))
    jobs = {"run_all": run_all, "drift": drift, "anomaly": anomaly,
            "digest": digest, "retrain_check": lambda: retrain_check(app),
            "scheduled_answers": scheduled_answers}
    for name, fn in jobs.items():
        expr = str(settings.get(f"{name}_schedule", "") or "").strip()
        if expr:
            scheduler.add(name, expr, fn)
    if app.store.scheduled_answers():
        scheduler.add("scheduled_answers", "* * * * *", scheduled_answers)
    agent_settings = getattr(app.config, "agents", None) or {}
    if agent_settings.get("enabled", True):
        for name, fn in (("agent_digest", agent_digest),
                         ("agent_anomaly", agent_anomaly)):
            expr = str(agent_settings.get(
                f"{name.removeprefix('agent_')}_schedule", "") or "").strip()
            if expr:
                scheduler.add(name, expr, fn)
    return scheduler


# --- Prometheus metrics -----------------------------------------------------
def _label(value) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def prometheus_metrics(store, adapter_name: str = "") -> str:
    analytics = store.question_analytics()
    catalog = store.load_catalog()
    lines = [
        "# HELP ocientai_questions_total Questions logged by outcome",
        "# TYPE ocientai_questions_total counter",
    ]
    for outcome, n in sorted((analytics.get("by_outcome") or {}).items()):
        lines.append(f'ocientai_questions_total{{outcome="{_label(outcome)}"}} {n}')
    lines += ["# HELP ocientai_question_latency_ms_avg Mean question latency",
              "# TYPE ocientai_question_latency_ms_avg gauge",
              f"ocientai_question_latency_ms_avg {analytics.get('avg_latency_ms') or 0}",
              "# HELP ocientai_catalog_tables Tables in the catalog",
              "# TYPE ocientai_catalog_tables gauge",
              f"ocientai_catalog_tables {len(catalog.tables) if catalog else 0}",
              "# HELP ocientai_catalog_version Catalog version (cache invalidation)",
              "# TYPE ocientai_catalog_version gauge",
              f"ocientai_catalog_version {store.catalog_version()}",
              "# HELP ocientai_examples Examples in the few-shot pool",
              "# TYPE ocientai_examples gauge",
              f"ocientai_examples {len(store.examples())}",
              "# HELP ocientai_alerts_total Stored anomaly alerts",
              "# TYPE ocientai_alerts_total counter",
              f"ocientai_alerts_total {len(store.alerts(limit=100000))}",
              "# HELP ocientai_up 1 when the app is serving",
              "# TYPE ocientai_up gauge",
              f'ocientai_up{{adapter="{_label(adapter_name)}"}} 1']
    return "\n".join(lines) + "\n"
