"""HTTP API (stdlib) + static frontend. FastAPI variant in fastapi_app.py."""
import gzip
import json
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ocientai.adapters.embeddings import make_embedder
from ocientai.adapters.factory import make_db_adapter
from ocientai.adapters.http_llm import make_llm_provider
from ocientai.config import AppConfig
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services import pipeline
from ocientai.services.chat import ChatEngine
from ocientai.services import drift as drift_svc
from ocientai.services import router as router_svc
from ocientai.services import security
from ocientai.services.store import Store
from ocientai.core.logging_setup import get_logger
from ocientai.core.util import env_get, error_payload
log = get_logger('api')

STATIC = Path(__file__).parent.parent / "static" / "index.html"


class StartupNotReady(RuntimeError):
    """Catalog still being built at startup; retry shortly (HTTP 503)."""
    status = 503
    code = "startup_not_ready"


class App:
    """Framework-free application core; both HTTP layers call this."""

    def __init__(self, config: AppConfig, db_path: str | None = None, adapter_name: str | None = None):
        self.config = config
        self.store = Store(config.store_path)
        # an explicit local db path implies sqlite unless an adapter is named
        self.adapter = make_db_adapter(adapter_name or ("sqlite" if db_path else config.default_adapter),
                                       db_path)
        from ocientai.adapters.pool import pooled_adapter
        self.adapter = pooled_adapter(
            self.adapter, int(config.perf_flag("pool_size", 2)),
            float(config.perf_flag("pool_timeout_seconds", 10)))
        embedder = make_embedder(config)
        if embedder is not None:
            embedder.batch_size = int(config.perf_flag("embedding_batch_size", 64))
        self._llm = make_llm_provider(config.llm)
        self._embedder = embedder
        self.engine = ChatEngine(self.adapter, self.store,
                                 self._llm, config,
                                 embedder=embedder,
                                 escalation_llm=router_svc.make_escalation_llm(config))
        # bounded chat concurrency: backpressure instead of thread pile-up
        self._chat_slots = threading.BoundedSemaphore(
            max(1, int(config.perf_flag("max_concurrent_questions", 4))))
        # ONE shared heavy-operation budget: startup pipeline, Run
        # All/metadata/profiling/glossary and export all draw from it,
        # so a burst of new tenants cannot run unbounded pipelines
        # in parallel on a 512MB instance (27 Dec 2026 OOM class).
        self._heavy_slots = threading.BoundedSemaphore(
            max(1, int(config.perf_flag("max_heavy_operations", 2))))
        # lazily created on first background startup (shared box so
        # tenant views see the same executor); idle Apps cost no threads
        self._startup_executor_box: dict[str, Any] = {}
        from ocientai.services.tenants import TenantRegistry
        self.tenants = TenantRegistry(config.store_path)
        # LRU + TTL tenant views: each view holds engine+store+pool,
        # so the registry must be bounded (probe-tenant burst OOM).
        self._tenant_views: OrderedDict[str, Any] = OrderedDict()
        self._tenant_last_used: dict[str, float] = {}
        self._tenant_lock = threading.Lock()
        self.scheduler = None
        self._evicted = False
        self.tenant_id = "default"
        self._init_startup_state()
        if config.perf_flag("prewarm", True):
            log.info("prewarm %s", self.store.prewarm())

    # --- startup: auto metadata+profiling+glossary when needed ---
    def _init_startup_state(self) -> None:
        self._startup_lock = threading.Lock()
        self._startup_done = threading.Event()
        self._startup_done.set()
        self._startup_thread: threading.Thread | None = None
        self._startup_state: dict[str, Any] = {
            "status": "not_started", "attempts": 0, "steps": [],
            "error": None, "reasons": []}

    def startup_state(self) -> dict:
        with self._startup_lock:
            return dict(self._startup_state)

    def _set_startup_state(self, **fields: Any) -> dict:
        with self._startup_lock:
            self._startup_state.update(fields)
            return dict(self._startup_state)

    def ensure_startup(self, background: bool = True) -> dict:
        """Single-flight startup repair (bounded retries, background).

        After a deploy the store is often empty or metadata-only
        (unprofiled, few_shots=0); serving chat then yields intermittent
        'No schema available'. Run only the missing pipeline stages and
        gate readiness/chat on completion. No-op when already ready or
        when [performance] auto_startup_pipeline=false."""
        if not self.config.perf_flag("auto_startup_pipeline", True):
            return self._set_startup_state(status="disabled")
        try:
            status = pipeline.store_catalog_status(self.store, self.config)
        except Exception as exc:  # store unreadable: worker will retry
            log.warning("startup catalog check failed: %s", exc)
            status = {"ready": False, "reasons": ["catalog_unreadable"]}
        if status["ready"]:
            self._startup_done.set()
            return self._set_startup_state(
                status="ready", error=None, reasons=[])
        with self._startup_lock:
            if self._startup_state["status"] == "running":
                return dict(self._startup_state)
            self._startup_state.update(
                status="running", error=None,
                reasons=list(status.get("reasons") or []))
            self._startup_done.clear()
            state = dict(self._startup_state)
        if background:
            # Bounded executor shared by all tenants: concurrent
            # startup for the SAME tenant is deduped by the status
            # check above; across tenants at most
            # max_heavy_operations pipelines run at once, the rest
            # queue as small job tuples instead of live threads.
            with self._tenant_lock:
                executor = self._startup_executor_box.get("executor")
                if executor is None:
                    executor = ThreadPoolExecutor(
                        max_workers=max(1, int(self.config.perf_flag(
                            "max_heavy_operations", 2))),
                        thread_name_prefix="ocientai-startup")
                    self._startup_executor_box["executor"] = executor
            executor.submit(self._startup_worker)
            return state
        self._startup_worker()
        return self.startup_state()

    def _startup_worker(self) -> None:
        if getattr(self, "_evicted", False):
            self._set_startup_state(status="evicted")
            self._startup_done.set()
            return
        with self._heavy_slots:
            self._startup_worker_inner()

    def _startup_worker_inner(self) -> None:
        attempts = max(1, min(5, int(
            self.config.perf_flag("startup_attempts", 3))))
        backoff = max(0.0, float(
            self.config.perf_flag("startup_retry_seconds", 2)))
        last_error: str | None = None
        try:
            for attempt in range(1, attempts + 1):
                self._set_startup_state(attempts=attempt)
                try:
                    report = pipeline.ensure_catalog_ready(
                        self.adapter, self.store, self.config)
                except Exception as exc:
                    last_error = str(exc)[:300]
                    log.warning("startup pipeline attempt %d/%d failed: %s",
                                attempt, attempts, exc)
                else:
                    after = report["after"]
                    if after["ready"]:
                        self._set_startup_state(
                            status="ready", steps=report["steps"],
                            error=None, reasons=[])
                        log.info("startup ready steps=%s", report["steps"])
                        return
                    last_error = None
                    self._set_startup_state(
                        steps=report["steps"],
                        reasons=list(after["reasons"]))
                    log.warning("startup degraded after %s: %s",
                                report["steps"], after["reasons"])
                    break  # stages ran; retrying identical work won't help
                if attempt < attempts and backoff:
                    time.sleep(backoff * attempt)
            self._set_startup_state(
                status="failed" if last_error else "degraded",
                error=last_error)
        finally:
            self._startup_done.set()

    def _await_startup(self) -> None:
        """Chat gate: never answer 'no schema' while startup is building
        it. Wait bounded, then 503 JSON (client can retry) instead of a
        confident clarify against a half-built catalog."""
        if self.startup_state()["status"] != "running":
            return
        try:
            if pipeline.store_catalog_status(
                    self.store, self.config)["ready"]:
                return
        except Exception:
            pass
        wait = max(0.0, min(120.0, float(
            self.config.perf_flag("startup_wait_seconds", 20))))
        if wait and self._startup_done.wait(wait):
            return
        if self.startup_state()["status"] == "running":
            raise StartupNotReady(
                "database catalog is still being prepared "
                "(metadata/profiling/glossary); retry in a few seconds")

    def _close_tenant_view(self, view: "App") -> None:
        """Evict: close pool + store so memory/connections return."""
        view._evicted = True
        try:
            pool = getattr(view.adapter, "pool", None)
            if pool is not None and view.adapter is not self.adapter:
                pool.close_all()
        except Exception as exc:
            log.debug("tenant pool close failed: %s", exc)
        try:
            view.store.close()
        except Exception as exc:
            log.debug("tenant store close failed: %s", exc)

    def _prune_tenant_views(self, keep: str) -> None:
        """TTL + LRU cap (config [performance]); busy views (startup
        running) are skipped and pruned on a later access."""
        cap = max(1, int(self.config.perf_flag("max_tenant_views", 8)))
        ttl = float(self.config.perf_flag("tenant_view_ttl_seconds", 900))
        now = time.monotonic()
        with self._tenant_lock:
            victims = []
            for tid, view in list(self._tenant_views.items()):
                expired = ttl > 0 and now - self._tenant_last_used.get(
                    tid, now) > ttl
                if tid != keep and expired and \
                        view.startup_state()["status"] != "running":
                    victims.append(tid)
            for tid in victims:
                self._close_tenant_view(self._tenant_views.pop(tid))
                self._tenant_last_used.pop(tid, None)
            while len(self._tenant_views) > cap:
                tid, view = next(iter(self._tenant_views.items()))
                if tid == keep or \
                        view.startup_state()["status"] == "running":
                    break
                self._tenant_views.pop(tid)
                self._tenant_last_used.pop(tid, None)
                self._close_tenant_view(view)

    def tenant_view(self, tenant_id: str = "default") -> "App":
        """Tenant-scoped view: own store file + engine, shared adapter/LLM.

        Views are LRU/TTL-bounded (max_tenant_views /
        tenant_view_ttl_seconds): a burst of new tenants evicts and
        closes the least-recently-used idle views instead of holding
        every engine+store+pool forever."""
        if tenant_id in ("", "default"):
            return self
        with self._tenant_lock:
            view = self._tenant_views.get(tenant_id)
            if view is not None:
                self._tenant_views.move_to_end(tenant_id)
                self._tenant_last_used[tenant_id] = time.monotonic()
                return view
        view = object.__new__(App)
        view.config = self.config
        from ocientai.adapters.factory import make_tenant_adapter
        from ocientai.adapters.pool import pooled_adapter
        tenant_settings = self.tenants.budgets(tenant_id)
        routed = make_tenant_adapter(tenant_settings, fallback=self.adapter)
        view.adapter = routed if routed is self.adapter else pooled_adapter(
            routed, int(self.config.perf_flag("pool_size", 2)),
            float(self.config.perf_flag("pool_timeout_seconds", 10)))
        view.store = Store(self.config.store_path, tenant_id=tenant_id)
        view.engine = ChatEngine(
            view.adapter, view.store, self._llm, self.config,
            embedder=self._embedder,
            escalation_llm=router_svc.make_escalation_llm(self.config))
        view._chat_slots = self._chat_slots
        view._heavy_slots = self._heavy_slots
        view._startup_executor_box = self._startup_executor_box
        view.tenants, view._tenant_views = self.tenants, self._tenant_views
        view._tenant_last_used = self._tenant_last_used
        view._tenant_lock = self._tenant_lock
        view._llm, view._embedder = self._llm, self._embedder
        view.scheduler = None
        view.tenant_id = tenant_id
        view._evicted = False
        view._init_startup_state()
        with self._tenant_lock:
            existing = self._tenant_views.get(tenant_id)
            if existing is not None:  # lost a creation race: keep one
                self._close_tenant_view(view)
                self._tenant_views.move_to_end(tenant_id)
                self._tenant_last_used[tenant_id] = time.monotonic()
                return existing
            self._tenant_views[tenant_id] = view
            self._tenant_last_used[tenant_id] = time.monotonic()
        self._prune_tenant_views(keep=tenant_id)
        # Serving mode was armed on the root app: a tenant with its
        # OWN routed source DB gets startup repair on first use. A
        # tenant sharing the root adapter must not auto-populate:
        # its catalog stays empty until onboarding/Run All, so
        # tenant isolation (no cross-tenant catalog) holds.
        if routed is not self.adapter and \
                self.startup_state()["status"] not in (
                    "not_started", "disabled"):
            view.ensure_startup(background=True)
        return view

    def chat(self, question: str, session_id: str = "", role: str | None = None,
             page: int | None = None, page_size: int | None = None,
             tenant_id: str = "default", trim_payload: bool = True) -> dict:
        view = self.tenant_view(tenant_id)
        if view is not self:
            return view.chat(question, session_id=session_id, role=role,
                             page=page, page_size=page_size,
                             trim_payload=trim_payload)
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question is required")
        self._await_startup()
        tid = getattr(self.store, "tenant_id", "default")
        self.tenants.check_budget(tid)  # BudgetExceeded -> HTTP 429
        with self._chat_slots:
            result = self.engine.ask(question, session_id=session_id, role=role)
        result = dict(result)
        tokens = int(result["cost"].get("tokens") or 0) \
            if isinstance(result.get("cost"), dict) else 0
        result["tenant_id"] = tid
        result["usage"] = self.tenants.record_usage(tid, tokens=tokens)
        result = self._sanitize_chart(result)
        if page is not None and result.get("rows") is not None:
            from ocientai.services.export import paginate
            paged = paginate(result["rows"], page,
                             page_size or int(self.config.perf_flag("page_size", 100)))
            result = {**result, "rows": paged["rows"],
                      "pagination": {k: v for k, v in paged.items() if k != "rows"}}
        elif trim_payload:
            result = self._trim_chat_payload(result)
        return result

    @staticmethod
    def _sanitize_chart(result: dict) -> dict:
        """Drop nonsensical chart specs at the API boundary,
        whatever produced them (composer, recommender, follow-up
        override): a pie needs a categorical dimension and more
        than one slice, and a percentage/share measure is never a
        categorical x.  Single-row percentage answers (percentage,
        average_with, average_without) must not render as a pie
        with x=percentage.  Legit grouped share pies (x=segment,
        y=share_pct, several rows) pass through untouched."""
        chart = result.get("chart")
        if not isinstance(chart, dict) or not chart:
            return result
        rows = result.get("rows")
        row_count = len(rows) if isinstance(rows, list) else None
        x = str(chart.get("x") or "")
        y = str(chart.get("y") or "")
        chart_type = str(chart.get("chart_type") or "")
        percentage_x = any(word in x.lower() for word in (
            "percentage", "percent", "_pct", "share"))
        if (chart_type == "pie" and (
                percentage_x or x == y
                or (row_count is not None and row_count <= 1))) or (
                percentage_x and row_count is not None
                and row_count <= 1):
            return {**result, "chart": None}
        return result

    def _trim_chat_payload(self, result: dict) -> dict:
        """Bound the chat response body. Unbounded rows / giant cells /
        internal debug fields make multi-MB JSON that proxies truncate
        (IncompleteRead) and slow clients time out on; the UI renders a
        page, export uses trim_payload=False for the full result."""
        out = {k: v for k, v in result.items()
               if not k.startswith("_")
               and k not in ("prompt", "schema_prompt", "debug", "trace")}
        rows = out.get("rows")
        if isinstance(rows, list):
            cap = max(1, int(self.config.perf_flag("max_chat_rows", 200)))
            cell_cap = max(100, int(
                self.config.perf_flag("max_chat_cell_chars", 2000)))
            trimmed = [
                [cell[:cell_cap] + "…" if isinstance(cell, str)
                 and len(cell) > cell_cap else cell for cell in row]
                if isinstance(row, (list, tuple)) else row
                for row in rows[:cap]]
            out["rows"] = trimmed
            out["total_rows"] = len(rows)
            out["rows_truncated"] = len(rows) > cap
        for key in ("warnings", "insights", "followups"):
            if isinstance(out.get(key), list) and len(out[key]) > 20:
                out[key] = out[key][:20]
        return out

    def health(self) -> dict:
        """Liveness only: process up. Readiness is /api/ready."""
        startup = self.startup_state()
        from ocientai.config import llm_only_from_env
        _llm_only = llm_only_from_env(
            bool(getattr(self.config, "llm_only", False)))
        return {"status": "ok", "adapter": self.adapter.name,
                "llm_provider": self.config.llm.provider,
                "llm_model": self.config.llm.model,
                "mock_mode": self.config.llm.provider == "mock",
                "llm_only": _llm_only,
                "mode": "llm_only_ablation" if _llm_only else "full",
                "startup": startup["status"],
                "degraded": startup["status"] in ("degraded", "failed")}

    def readiness(self) -> dict:
        """Ready only when questions can actually be answered: store up,
        catalog present AND profiled, glossary + few-shot examples built,
        startup repair not still running. Anything less is degraded
        (503) with reasons, never a false-positive ready."""
        checks: dict[str, bool] = {}
        reasons: list[str] = []
        try:
            self.store.conn.execute("SELECT 1").fetchone()
            checks["store"] = True
        except Exception as exc:
            log.warning("readiness store check failed: %s", exc)
            checks["store"] = False
            reasons.append("store_unavailable")
        try:
            status = pipeline.store_catalog_status(self.store, self.config)
        except Exception as exc:
            log.warning("readiness catalog check failed: %s", exc)
            status = {"ready": False, "reasons": ["catalog_unreadable"],
                      "tables": 0, "profiled_tables": 0,
                      "unprofiled_tables": [], "examples": 0,
                      "glossary_terms": 0}
        checks["catalog"] = status["tables"] > 0
        checks["profiled"] = checks["catalog"] and \
            not status["unprofiled_tables"]
        checks["glossary"] = status["glossary_terms"] > 0
        checks["examples"] = status["examples"] > 0 or int(
            getattr(self.config, "examples_per_table", 10) or 0) <= 0
        checks["adapter"] = bool(getattr(self.adapter, "name", ""))
        startup = self.startup_state()
        checks["startup"] = startup["status"] != "running"
        reasons.extend(status["reasons"])
        if startup["status"] == "running":
            reasons.append("startup_running")
        elif startup["status"] in ("degraded", "failed") and \
                not status["ready"]:
            reasons.append(f"startup_{startup['status']}")
        ready = all(checks.values()) and status["ready"]
        try:
            version = self.store.catalog_version()
        except Exception:
            version = 0
        return {"ready": ready, "degraded": not ready,
                "checks": checks, "reasons": sorted(set(reasons)),
                "tables": status["tables"],
                "profiled_tables": status["profiled_tables"],
                "unprofiled_tables": status["unprofiled_tables"],
                "examples": status["examples"],
                "few_shots": status["examples"],
                "glossary_terms": status["glossary_terms"],
                "startup": startup,
                "catalog_version": version}

    def export_rows(self, body: dict) -> tuple[list[str], list, str]:
        """(columns, rows, format); SQL validated read-only, LIMIT
        clamped, row+byte capped, under the heavy-op budget.
        Prefer export_chunks() for HTTP: it streams."""
        with self._heavy_slots:
            return self._export_rows_inner(body)

    def _export_sql(self, body: dict):
        from ocientai.services import guardrails
        limit = int(self.config.perf_flag("export_row_limit", 20000))
        sql = guardrails.apply_limit(
            guardrails.validate_sql(body["sql"]), limit,
            getattr(self.adapter, "dialect", "ansi"))
        byte_limit = int(self.config.perf_flag(
            "export_byte_limit", 32 * 1024 * 1024))
        return sql, limit, byte_limit

    def _export_rows_inner(self, body: dict):
        fmt = body.get("format", "csv")
        if body.get("sql"):
            from ocientai.services.result_budget import execute_bounded
            sql, limit, byte_limit = self._export_sql(body)
            columns, rows = execute_bounded(
                self.adapter, sql, limit,
                self.config.query_timeout_seconds, byte_limit=byte_limit)
            return columns, rows, fmt
        result = self.chat(body["question"], session_id=body.get("session_id", ""),
                           role=body.get("role"), trim_payload=False)
        return result.get("columns", []), result.get("rows", []), fmt

    def export_chunks(self, body: dict):
        """Yield (content_type, fmt, chunk iterator) streaming rows
        straight from the cursor to the exporter under the heavy-op
        budget -- no materialised copy of the whole result."""
        from ocientai.services.export import EXPORTERS
        fmt = body.get("format", "csv")
        exporter, content_type = EXPORTERS.get(fmt, EXPORTERS["csv"])
        stream = getattr(self.adapter, "stream_readonly", None)
        if body.get("sql") and callable(stream):
            sql, limit, byte_limit = self._export_sql(body)

            def gen():
                with self._heavy_slots:
                    with stream(sql, limit,
                                self.config.query_timeout_seconds,
                                byte_limit=byte_limit) as (columns, rows):
                        yield from exporter(columns, rows)
            return content_type, fmt, gen()
        columns, rows, fmt = self.export_rows(body)
        return content_type, fmt, exporter(columns, rows)

    def run(self, kind: str) -> dict:
        with self._heavy_slots:
            return self._run_inner(kind)

    def _run_inner(self, kind: str) -> dict:
        if kind == "metadata":
            catalog = pipeline.run_metadata(self.adapter, self.store)
            return {"tables": len(catalog.tables)}
        if kind == "profiling":
            catalog = pipeline.run_profiling(self.adapter, self.store, self.config)
            return {"tables": len(catalog.tables), "joins": len(catalog.joins)}
        if kind == "glossary":
            terms = pipeline.run_glossary(self.store, adapter=self.adapter,
                                          config=self.config)
            return {"glossary_terms": len(terms),
                    "examples_by_table": self.store.examples_by_table()}
        if kind == "all":
            result = pipeline.run_all(self.adapter, self.store, self.config)
            self._refresh_startup_state()
            return result
        raise ValueError(f"unknown run kind: {kind}")

    def _refresh_startup_state(self) -> None:
        try:
            if pipeline.store_catalog_status(
                    self.store, self.config)["ready"]:
                self._startup_done.set()
                self._set_startup_state(status="ready", error=None,
                                        reasons=[])
        except Exception:
            pass

    def refresh(self, scope: str, table: str, column: str | None = None) -> dict:
        """Granular refresh: one table, one column, or values only."""
        if scope == "table":
            return pipeline.refresh_table(self.adapter, self.store, self.config, table)
        if scope == "column":
            if not column:
                raise ValueError("column refresh needs a column name")
            return pipeline.refresh_column(self.adapter, self.store, self.config,
                                           table, column)
        if scope == "values":
            return pipeline.refresh_values(self.adapter, self.store, self.config,
                                           table, column)
        raise ValueError(f"unknown refresh scope: {scope}")

    def mine_history(self) -> dict:
        from ocientai.services.history_mining import mine_history
        llm = self.engine.llm if self.config.llm.provider != "mock" else None
        return mine_history(self.adapter, self.store, self.config, llm=llm)

    def ui_config(self) -> dict:
        from ocientai.services.rules_config import load_rules
        return load_rules("ui", getattr(self, "tenant_id", "default"))

    def suggestions(self, limit: int = 8) -> dict:
        from ocientai.services.suggestions import build_suggestions
        return build_suggestions(self.store, limit)

    def preflight(self) -> dict:
        from ocientai.services.preflight import run_preflight
        return run_preflight(self.adapter, self.store, self.config)

    def onboard(self, tenant_id: str, budgets: dict | None = None,
                golden: list[dict] | None = None) -> dict:
        from ocientai.services.onboarding import onboard_tenant
        return onboard_tenant(self, tenant_id, budgets=budgets, golden=golden)

    def accuracy(self, run: bool = False) -> dict:
        from ocientai.services import accuracy as acc
        if run:
            return acc.run_golden(self.engine, self.store, self.adapter,
                                  self.config)
        return acc.dashboard(self.store)

    def catalog(self) -> dict:
        catalog = self.store.load_catalog()
        return asdict(catalog) if catalog else {"tables": [], "joins": []}

    def glossary(self) -> list[dict]:
        return [asdict(t) for t in self.store.load_glossary()]

    def upsert_term(self, payload: dict) -> dict:
        """Human glossary edit/add; validated, source=human so auto
        regeneration (Run Glossary) never overwrites it."""
        name = str(payload.get("term") or "").strip()
        if not name or len(name) > 120:
            raise ValueError("term is required (max 120 chars)")
        synonyms = payload.get("synonyms", [])
        if isinstance(synonyms, str):
            synonyms = [s.strip() for s in synonyms.split(",") if s.strip()]
        if not isinstance(synonyms, list) or \
                not all(isinstance(s, str) and s.strip() for s in synonyms):
            raise ValueError("synonyms must be a list of non-empty strings")
        kind = str(payload.get("kind") or "term")
        if kind not in ("term", "metric", "entity"):
            raise ValueError("kind must be term, metric or entity")
        term = GlossaryTerm(
            term=name, definition=str(payload.get("definition") or "")[:2000],
            synonyms=[s.strip()[:120] for s in synonyms[:50]],
            maps_to=str(payload.get("maps_to") or "")[:500], kind=kind)
        return asdict(self.store.upsert_term(term))

    def upsert_metric(self, payload: dict) -> dict:
        """Human metric edit/add; validated, source=human so auto
        regeneration never overwrites it. Expression must be a plain
        aggregate expression -- no statements, no DDL/DML keywords."""
        import re
        name = str(payload.get("name") or "").strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]{0,79}", name):
            raise ValueError("metric name must start with a letter "
                             "(letters, digits, _ or space, max 80 chars)")
        expression = str(payload.get("expression") or "").strip()
        if not expression or len(expression) > 1000 or ";" in expression or \
                re.search(r"\b(insert|update|delete|drop|alter|create|"
                          r"truncate|grant|merge|copy)\b", expression, re.I):
            raise ValueError("expression is required and must be a single "
                             "read-only aggregate expression")
        metric = {"name": name, "expression": expression,
                  "definition": str(payload.get("definition") or "")[:2000],
                  "synonyms": [str(s).strip()[:120] for s in
                               (payload.get("synonyms") or [])
                               if str(s).strip()][:50]
                  if isinstance(payload.get("synonyms") or [], list) else []}
        return self.store.upsert_metric(metric)

    def improvements_report(self) -> dict:
        from ocientai.services import improvements as imp
        catalog = self.store.load_catalog()
        if not catalog:
            return {"catalog": None, "note": "Run All first"}
        return {"profile_quality": imp.profile_quality(catalog),
                "lineage": imp.lineage(catalog, self.store.load_glossary(), self.store.load_metrics()),
                "glossary_conflicts": imp.glossary_conflicts(self.store.load_glossary(), self.store.load_metrics()),
                "benchmark": imp.benchmark_summary(self.store),
                "intent_calibration": imp.intent_calibration(self.store.feedback_rows()),
                "history_threshold": imp.history_threshold_suggestion(self.store.history_candidates()),
                "cache_tuning": imp.cache_tuning(ttl_seconds=int(self.config.ai_flag("cache_ttl_seconds", 3600))),
                "scheduler_history": self.store.scheduler_history()}

    def semantic_export(self) -> dict:
        from ocientai.services import improvements as imp
        catalog = self.store.load_catalog()
        if not catalog: raise ValueError("Run All first")
        return imp.semantic_export(catalog, self.store.load_glossary(), self.store.load_metrics())

    def semantic_import(self, payload: dict) -> dict:
        """Import glossary/metrics from a semantic export; returns diff.
        Catalog tables are not overwritten (source DB stays truth)."""
        from ocientai.services import improvements as imp
        before = self.semantic_export()
        for g in payload.get("glossary", []):
            self.upsert_term(g)
        for m in payload.get("metrics", []):
            self.upsert_metric(m)
        return {"diff": imp.semantic_diff(before, self.semantic_export()),
                "imported_glossary": len(payload.get("glossary", [])),
                "imported_metrics": len(payload.get("metrics", []))}


def _learn_from_correction(store, question: str, corrected: str):
    """Single-token wording correction -> tenant-local synonym.
    e.g. 'sales by city' corrected to 'revenue by city' learns sales->revenue."""
    a = question.lower().strip(" ?").split()
    b = corrected.lower().strip(" ?").split()
    if len(a) != len(b):
        return None
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) != 1:
        return None
    return store.learn_synonym(diffs[0][0], diffs[0][1])


class _Handler(BaseHTTPRequestHandler):
    """Table-driven router: exact-path tables + prefix routes, with
    small handler methods for the non-trivial endpoints.

    HTTP/1.1 keep-alive done correctly: every response carries
    Content-Length or chunked encoding, request bodies are always
    consumed before the next request on the connection, a response is
    serialised fully before any byte is written (never partial JSON),
    headers+body go out in a single write, and a broken pipe never
    triggers a second response. The previous HTTP/1.0 default +
    unconsumed bodies + error-after-partial-write produced
    truncated/IncompleteRead responses behind proxies.

    Two proxy-era failure modes are bounded here as well: idle
    keep-alive connections must not hold the bounded handler-thread
    pool (a proxy pooling upstream connections otherwise stalls
    every new request until its own timeout kills it mid-response
    -- the urllib IncompleteRead pattern, while curl's fresh
    connection per request stayed fine), so waiting for the next
    request line gets a short idle timeout; and a slow chat
    computation sends chunked heartbeat whitespace so no proxy
    sees an idle connection and closes it before the answer."""

    app: App  # set per-instance-class by make_handler
    limiter: security.RateLimiter
    protocol_version = "HTTP/1.1"
    server_version = "OcientAI"
    sys_version = ""
    timeout = 60  # per socket read/write during a request

    def _idle_timeout(self) -> float:
        try:
            value = float(self.app.config.perf_flag(
                "http_keep_alive_idle_seconds", 5))
        except Exception:
            value = 5.0
        return max(0.5, min(30.0, value))

    def handle_one_request(self) -> None:
        # Short timeout while waiting for the (next) request line:
        # idle keep-alive / pre-opened proxy connections release
        # their handler thread in seconds, not a minute.
        try:
            self.connection.settimeout(self._idle_timeout())
        except (OSError, AttributeError):
            pass
        super().handle_one_request()

    def parse_request(self) -> bool:
        # Request line arrived: restore the full timeout for
        # headers, body upload and the response write.
        try:
            self.connection.settimeout(self.timeout)
        except (OSError, AttributeError):
            pass
        return super().parse_request()

    def setup(self) -> None:
        super().setup()
        try:  # small JSON responses: no Nagle/delayed-ACK stalls
            self.connection.setsockopt(
                socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except (OSError, AttributeError):
            pass

    def log_message(self, format: str, *args: object) -> None:
        log.debug("http %s", format % args if args else format)

    def _cors_origin(self) -> str | None:
        """Allowed CORS origin for cross-site UIs (GitHub Pages -> backend).

        OA_CORS_ORIGINS: comma list, default "*" (API key still enforced).
        Set it to your Pages origin in production to tighten this."""
        origin = self.headers.get("Origin")
        if not origin:
            return None
        allowed = [o.strip() for o in env_get("CORS_ORIGINS", "*").split(",")]
        return origin if ("*" in allowed or origin in allowed) else None

    def _send_cors(self) -> None:
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, TimeoutError,
                OSError) as exc:
            log.debug("client disconnected during response: %s", exc)
            self.close_connection = True
            return False

    def _send(self, payload: object, status: int = 200,
              content_type: str = "application/json",
              extra_headers: dict | None = None,
              head_only: bool = False) -> bool:
        """Serialise fully, then write headers+body once with an exact
        Content-Length. Returns False (never raises) on broken pipe."""
        if getattr(self, "_sent", False):
            self.close_connection = True
            return False
        if isinstance(payload, bytes):
            body = payload
        elif isinstance(payload, str):
            body = payload.encode()
        else:
            body = json.dumps(payload, default=str,
                              separators=(",", ":")).encode()
        headers = dict(extra_headers or {})
        if (not head_only and len(body) > 1024
                and "gzip" in (self.headers.get("Accept-Encoding") or "")
                and content_type.split(";")[0] in (
                    "application/json", "text/html", "text/plain",
                    "text/yaml")):
            body = gzip.compress(body)
            headers["Content-Encoding"] = "gzip"
            headers["Vary"] = "Accept-Encoding"
        self._sent = True
        try:
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", content_type)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection",
                             "close" if self.close_connection
                             else "keep-alive")
            # Headers and body in ONE write: flushing headers first
            # lets a proxy start a chunked response to the client
            # and then truncate it if the body write stalls or the
            # connection is recycled between the two writes.
            self._headers_buffer.append(b"\r\n")
            head = b"".join(self._headers_buffer)
            self._headers_buffer = []
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            log.debug("client disconnected during headers: %s", exc)
            self.close_connection = True
            return False
        return self._write(head if head_only else head + body)

    def _send_error(self, exc: Exception) -> None:
        """Complete JSON error, exactly once. If a response already
        started, close instead of writing a second response into the
        stream (which clients see as truncation/garbling)."""
        if getattr(self, "_sent", False):
            self.close_connection = True
            return
        status = int(getattr(exc, "status", 0) or 0)
        if not status:
            status = 400 if isinstance(
                exc, (ValueError, KeyError, TypeError)) else 500
        if status >= 500:
            log.exception("request failed: %s %s",
                          self.command, self.path)
        payload = error_payload(exc)
        if getattr(exc, "code", None):
            payload["code"] = exc.code  # type: ignore[attr-defined]
        elif status == 400:
            payload["code"] = "validation_error"
        elif status == 503:
            payload["code"] = "service_unavailable"
        self._send(payload, status)

    def _send_chunked_start(self, status: int, content_type: str,
                            extra_headers: dict | None = None) -> bool:
        if getattr(self, "_sent", False):
            self.close_connection = True
            return False
        self._sent = True
        try:
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", content_type)
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection",
                             "close" if self.close_connection
                             else "keep-alive")
            self.end_headers()
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            return False

    def _write_chunk(self, data: bytes) -> bool:
        if not data:
            return True
        return self._write(b"%X\r\n" % len(data) + data + b"\r\n")

    def _end_chunked(self) -> None:
        self._write(b"0\r\n\r\n")

    def _t(self) -> App:
        """Tenant-scoped app view for this request (default if no header)."""
        return self.app.tenant_view(getattr(self, "_tenant_id", "default"))

    def _gate(self) -> bool:
        """Auth + rate limit + audit for /api/* (health stays public)."""
        path = urlparse(self.path).path
        if path.startswith("/api/v1/"):
            self.path = "/api/" + path[len("/api/v1/"):]
            path = urlparse(self.path).path
        if path in ("/mcp", "/api/agent/ask"):
            return self._gate_remote()
        if path in ("/api/health", "/api/ready", "/metrics") or \
                not path.startswith("/api/"):
            return True
        client = self.client_address[0]
        status = 200
        self._tenant_id = "default"
        try:
            from ocientai.services.sso import sso_config, validate_bearer
            auth = self.headers.get("Authorization", "")
            if sso_config(self.app.config)["enabled"] and auth.startswith("Bearer "):
                verdict = validate_bearer(auth[7:], self.app.config)
                if not verdict["ok"]:
                    raise PermissionError(verdict["error"])
                self._sso = verdict
                self._tenant_id = verdict.get("tenant_id") or "default"
            else:
                self._tenant_id = self.app.tenants.authenticate(
                    self.headers.get("X-Tenant-Id"),
                    self.headers.get("X-Tenant-Key"))
        except Exception:
            status = 403
        if status == 200 and not security.check_api_key(self.app.config.api_key,
                                      security.extract_api_key(self.headers)):
            status = 401
        elif status == 200 and not self.limiter.allow(client):
            status = 429
        if self.app.config.audit_log:  # audit must never kill the request
            try:
                self._t().store.add_audit(
                    client, f"{self.command} {self.path}", status)
            except Exception as exc:
                log.warning("audit log failed: %s", exc)
        if status == 403:
            self._send({"error": "invalid tenant id/key",
                        "code": "forbidden"}, 403)
        elif status == 401:
            self._send({"error": "unauthorized", "code": "unauthorized"}, 401)
        elif status == 429:
            self._send({"error": "rate limit exceeded",
                        "code": "rate_limited"}, 429)
        return status == 200

    def _gate_remote(self) -> bool:
        """Fail-closed auth for remote MCP + agent endpoint.

        No API key configured -> disabled (503) unless config
        [mcp] allow_insecure=true (local dev only). Tenant from
        X-Tenant-Id/X-Tenant-Key (or SSO bearer), rate-limited per
        tenant+IP. Never cross-tenant: handlers use self._t()."""
        if not self.app.config.mcp_flag("remote_enabled", True):
            self._send({"error": "remote MCP disabled in config [mcp]",
                        "code": "mcp_disabled"}, 503)
            return False
        client = self.client_address[0]
        self._tenant_id = "default"
        try:
            from ocientai.services.sso import sso_config, validate_bearer
            auth = self.headers.get("Authorization", "")
            if sso_config(self.app.config)["enabled"] and auth.startswith("Bearer ") \
                    and security.extract_api_key(self.headers) != self.app.config.api_key:
                verdict = validate_bearer(auth[7:], self.app.config)
                if not verdict["ok"]:
                    raise PermissionError(verdict["error"])
                self._tenant_id = verdict.get("tenant_id") or "default"
            else:
                self._tenant_id = self.app.tenants.authenticate(
                    self.headers.get("X-Tenant-Id"),
                    self.headers.get("X-Tenant-Key"))
        except Exception:
            self._send({"error": "invalid tenant id/key",
                        "code": "forbidden"}, 403)
            return False
        if not self.app.config.api_key:
            if not self.app.config.mcp_flag("allow_insecure", False):
                self._send({"error": "remote MCP disabled: set OA_API_KEY "
                            "(or [mcp] allow_insecure=true for local dev)",
                            "code": "mcp_no_api_key"}, 503)
                return False
        elif not security.check_api_key(
                self.app.config.api_key,
                security.extract_api_key(self.headers)):
            self._send({"error": "unauthorized", "code": "unauthorized"}, 401)
            return False
        limiter = getattr(self, "mcp_limiter", None)
        if limiter is None:
            limiter = security.RateLimiter(int(
                self.app.config.mcp_flag("rate_limit_per_minute", 60)))
            type(self).mcp_limiter = limiter
        if not limiter.allow(f"{self._tenant_id}:{client}"):
            self._send({"error": "rate limit exceeded",
                        "code": "rate_limited"}, 429)
            return False
        return True

    def _post_mcp(self) -> None:
        from ocientai.mcp_server import handle as mcp_handle
        raw = self._read_raw_body()
        try:
            parsed = json.loads(raw) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send({"jsonrpc": "2.0", "id": None, "error": {
                "code": -32700, "message": "parse error"}}, 400)
            return
        requests = parsed if isinstance(parsed, list) else [parsed]
        responses = []
        for req in requests:
            if not isinstance(req, dict):
                continue
            resp = mcp_handle(self.app, req, remote=True,
                              tenant_id=getattr(self, "_tenant_id", "default"),
                              actor=self.client_address[0])
            if resp is not None:
                responses.append(resp)
        if not responses:  # notifications only
            self._send({}, 202)
        elif isinstance(parsed, list):
            self._send(responses)
        else:
            self._send(responses[0])

    def _post_agent_ask(self) -> None:
        from ocientai.services.agents import agent_ask
        body = self._body()
        result = agent_ask(self.app, body.get("question", ""),
                           tenant_id=getattr(self, "_tenant_id", "default"),
                           session_id=body.get("session_id", ""))
        if self.app.config.audit_log:
            try:
                self._t().store.add_audit(
                    self.client_address[0], "agent:ask", 200,
                    json.dumps({"tenant": self._tenant_id,
                                "clarify": result.get("clarify"),
                                "question_hash": result.get("question_hash")}))
            except Exception as exc:
                log.warning("audit log failed: %s", exc)
        self._send(result)

    def _read_raw_body(self) -> bytes:
        """Read and cache the request body exactly once, bounded.

        Always consumed (even for routes that ignore it and auth
        failures) so keep-alive connections never parse leftover body
        bytes as the next request line."""
        if getattr(self, "_raw_body", None) is not None:
            return self._raw_body
        cap = max(1024, int(self.app.config.perf_flag(
            "max_request_bytes", 1_000_000)))
        transfer = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer:
            chunks, total = [], 0
            while True:
                size_line = self.rfile.readline(65536).strip()
                try:
                    size = int(size_line.split(b";")[0], 16)
                except ValueError:
                    raise ValueError("invalid chunked request body") from None
                if size == 0:
                    while self.rfile.readline(65536) not in (b"\r\n", b"\n", b""):
                        pass
                    break
                total += size
                if total > cap:
                    raise ValueError("request body too large")
                chunk = self.rfile.read(size)
                if len(chunk) != size:
                    raise ValueError("incomplete request body")
                chunks.append(chunk)
                self.rfile.read(2)  # trailing CRLF
            self._raw_body = b"".join(chunks)
            return self._raw_body
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._raw_body = b""
            return self._raw_body
        try:
            length = int(raw_length)
        except ValueError:
            raise ValueError("invalid Content-Length") from None
        if length < 0 or length > cap:
            raise ValueError("request body too large")
        body = self.rfile.read(length) if length else b""
        if len(body) != length:
            raise ValueError("incomplete request body")
        self._raw_body = body
        return body

    def _body(self) -> dict:
        raw = self._read_raw_body()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise ValueError("invalid JSON body") from None
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _handle(self, dispatch: Callable[[], None]) -> None:
        self._sent = False
        self._raw_body = None
        self._tenant_id = "default"
        try:
            self._read_raw_body()
            if self._gate():
                dispatch()
        except Exception as exc:
            self._send_error(exc)

    # --- GET handlers ---
    def _get_index(self) -> None:
        self._send(STATIC.read_bytes(), content_type="text/html")

    def _get_ready(self) -> None:
        ready = self._t().readiness()
        self._send(ready, 200 if ready["ready"] else 503)

    def _get_metrics_text(self) -> None:
        from ocientai.services.automation import prometheus_metrics
        self._send(prometheus_metrics(self._t().store, self._t().adapter.name).encode(),
                   content_type="text/plain; version=0.0.4")

    def _get_digest(self) -> None:
        from ocientai.services.audit import report_digest
        self._send(report_digest(self._t().store, self.app.config))

    def _get_glossary_conflicts(self) -> None:
        from ocientai.services.audit import synonym_conflicts
        self._send(synonym_conflicts(self._t().store.load_glossary(),
                                     self._t().store.load_metrics()))

    def _get_osi(self) -> None:
        from ocientai.services.audit import export_osi_yaml
        self._send(export_osi_yaml(self._t().store.load_catalog(),
                                   self._t().store.load_glossary(),
                                   self._t().store.load_metrics()).encode(),
                   content_type="text/yaml")

    def _get_canary(self) -> None:
        from ocientai.services import future as future_svc
        session = self.path.split("session=")[-1] if "session=" in self.path else ""
        self._send(future_svc.canary_resolve(self.app.config, session))

    def _get_eval_report(self) -> None:
        from ocientai.services.eval import regression_report
        self._send(regression_report(self._t().store))

    def _get_routes(self) -> dict[str, Callable[[], None]]:
        send = self._send
        return {
            "/": self._get_index,
            "/index.html": self._get_index,
            "/api/health": lambda: send(self._t().health()),
            "/api/ready": self._get_ready,
            "/metrics": self._get_metrics_text,
            "/api/catalog": lambda: send(self._t().catalog()),
            "/api/suggestions": lambda: send(self._t().suggestions()),
            "/api/ui-config": lambda: send(self._t().ui_config()),
            "/api/preflight": lambda: send(self._t().preflight()),
            "/api/glossary": lambda: send(self._t().glossary()),
            "/api/audit": lambda: send(self._t().store.audit()),
            "/api/history": lambda: send(self._t().store.history()),
            "/api/question-analytics": lambda: send(self._t().store.question_analytics()),
            "/api/metrics": lambda: send(self._t().store.load_metrics()),
            "/api/active-learning": lambda: send(self._t().store.active_learning_queue()),
            "/api/history/candidates": lambda: send(self._t().store.history_candidates()),
            "/api/saved-questions": lambda: send(self._t().store.saved_questions()),
            "/api/digest": self._get_digest,
            "/api/glossary/conflicts": self._get_glossary_conflicts,
            "/api/osi": self._get_osi,
            "/api/alerts": lambda: send(self._t().store.alerts()),
            "/api/eval-report": self._get_eval_report,
            "/api/accuracy": lambda: send(self._t().accuracy()),
            "/api/tenants": lambda: send(self.app.tenants.list()),
            "/api/usage": lambda: send(self.app.tenants.usage_summary(
                getattr(self, "_tenant_id", "default"))),
            "/api/tenant-metrics": self._get_tenant_metrics,
            "/api/openapi.json": lambda: send(self._openapi()),
            "/api/improvements": lambda: send(self._t().improvements_report()),
            "/api/benchmark": lambda: send(__import__("ocientai.services.improvements", fromlist=["benchmark_summary"]).benchmark_summary(self._t().store)),
            "/api/semantic/export": lambda: send(self._t().semantic_export()),
            "/api/glossary/versions": lambda: send(self._t().store.glossary_versions()),
            "/api/synonym-proposals": lambda: send(self._t().store.synonym_proposals()),
            "/api/documents": lambda: send([{"id": d["id"], "title": d["title"]} for d in self._t().store.documents()]),
            "/api/scheduled-answers": lambda: send(self._t().store.scheduled_answers()),
            "/api/scheduler/history": lambda: send(self._t().store.scheduler_history()),
            "/api/embed/widget": lambda: send(__import__("ocientai.services.improvements", fromlist=["embed_widget_html"]).embed_widget_html().encode(), content_type="text/html"),
        }

    def _openapi(self) -> dict:
        from ocientai.services.improvements import openapi_spec
        routes = [("GET", p) for p in self._get_routes()] + \
                 [("POST", p) for p in self._post_routes()] + \
                 [("PUT", "/api/glossary"), ("PUT", "/api/metrics")]
        return openapi_spec(routes)

    def _get_tenant_metrics(self) -> None:
        """Per-tenant observability: usage/budgets + accuracy +
        question analytics in one call (tenant-isolated)."""
        tenant_id = getattr(self, "_tenant_id", "default")
        self._send({
            "tenant_id": tenant_id,
            "usage": self.app.tenants.usage_summary(tenant_id),
            "accuracy": self._t().accuracy(),
            "questions": self._t().store.question_analytics(),
        })

    # --- POST handlers ---
    def _post_run(self) -> None:
        self._send(self._t().run(self.path.rsplit("/", 1)[-1]))

    def _post_chat(self) -> None:
        body = self._body()
        question = body.get("question", "")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question is required")
        app = self._t()

        def compute() -> dict:
            return app.chat(question,
                            session_id=body.get("session_id", ""),
                            role=body.get("role"),
                            page=body.get("page"),
                            page_size=body.get("page_size"))

        # Fast path unchanged: complete JSON with Content-Length,
        # real HTTP status on error.  Only a computation still
        # running after the heartbeat threshold switches to
        # chunked encoding with whitespace heartbeat chunks (JSON
        # allows leading whitespace; urllib/curl/fetch all parse
        # it), so a proxy never sees an idle connection to close
        # mid-answer.  An error after heartbeats began can no
        # longer change the status line, so it travels as the
        # usual error JSON body with code/status fields.
        try:
            threshold = float(self.app.config.perf_flag(
                "http_heartbeat_after_seconds", 4))
        except Exception:
            threshold = 4.0
        threshold = max(0.01, min(30.0, threshold))
        outcome: dict[str, Any] = {}

        def run() -> None:
            try:
                outcome["result"] = compute()
            except Exception as exc:  # noqa: BLE001 - re-raised below
                outcome["error"] = exc

        worker = threading.Thread(target=run, daemon=True,
                                  name="ocientai-chat")
        worker.start()
        worker.join(threshold)
        if not worker.is_alive():
            if "error" in outcome:
                raise outcome["error"]
            self._send(outcome["result"])
            return
        if not self._send_chunked_start(200, "application/json"):
            return
        try:
            while worker.is_alive():
                if not self._write_chunk(b" "):
                    return
                worker.join(threshold)
            if "error" in outcome:
                exc = outcome["error"]
                payload = error_payload(exc)
                payload["code"] = getattr(exc, "code", None) or (
                    "validation_error" if isinstance(
                        exc, (ValueError, KeyError, TypeError))
                    else "internal_error")
                payload["status"] = int(
                    getattr(exc, "status", 0) or (
                        400 if isinstance(
                            exc, (ValueError, KeyError, TypeError))
                        else 500))
                data = json.dumps(payload, default=str,
                                  separators=(",", ":")).encode()
            else:
                data = json.dumps(outcome["result"], default=str,
                                  separators=(",", ":")).encode()
            self._write_chunk(data)
        finally:
            self._end_chunked()

    def _post_refresh(self) -> None:
        parts = [p for p in self.path.split("/") if p][2:]
        # /api/refresh/table/{t} | /column/{t}/{c} | /values/{t}[/{c}]
        scope = parts[0] if parts else ""
        table = parts[1] if len(parts) > 1 else ""
        column = parts[2] if len(parts) > 2 else None
        if not table:
            body = self._body()
            scope, table, column = (body.get("scope", scope),
                                    body.get("table", ""),
                                    body.get("column"))
        self._send(self._t().refresh(scope, table, column))

    def _post_history_candidate(self) -> None:
        parts = [p for p in self.path.split("/") if p]
        candidate_id, action = int(parts[3]), parts[4]
        if action not in ("approve", "reject"):
            raise ValueError(f"unknown action: {action}")
        self._send(self._t().store.decide_history_candidate(
            candidate_id, approve=action == "approve"))

    def _post_anomaly_check(self) -> None:
        from ocientai.services.watcher import check_anomalies
        body = self._body()
        self._send(check_anomalies(self._t().adapter, self._t().store, self.app.config,
                                   update_baseline=bool(body.get("update_baseline"))))

    def _post_drift(self) -> None:
        self._send(drift_svc.check_drift(self._t().adapter, self._t().store, self.app.config))

    def _post_active_learning_label(self) -> None:
        body = self._body()
        self._send(self._t().store.label_active_learning(
            int(body["id"]), body["label_sql"]))

    def _post_voice(self) -> None:
        from ocientai.adapters.voice import make_voice
        stt, tts = make_voice(self.app.config)
        if stt is None:
            self._send({"error": "voice disabled in config [ai] voice_enabled"}, 400)
        else:
            body = self._body()
            text = stt.transcribe(body.get("text", "").encode(),
                                  body.get("language", "en"))
            result = self._t().engine.ask(text, session_id=body.get("session_id", ""))
            result["spoken"] = tts.synthesise(
                result["answer"], body.get("language", "en")).decode()
            self._send(result)

    def _post_saved_question(self) -> None:
        body = self._body()
        self._send(self._t().store.save_question(
            body.get("name", body["question"][:60]),
            body["question"], body.get("sql", "")))

    def _post_osi_import(self) -> None:
        from ocientai.services.audit import import_osi_yaml
        body = self._body()
        self._send(import_osi_yaml(body.get("yaml", "")))

    def _post_feedback(self) -> None:
        body = self._body()
        verdict = {"ok": True, "flags": []}
        if self.app.config.future_flag("feedback_poisoning_check", True):
            from ocientai.services import future as future_svc
            verdict = future_svc.feedback_poisoning_check(
                self._t().store, body["question"], int(body["rating"]))
        learned = None
        if verdict["ok"]:
            self._t().store.add_feedback(body["question"], body.get("sql", ""),
                                   int(body["rating"]))
            if body.get("correction_sql"):
                self._t().store.add_example(body["question"],
                                            body["correction_sql"],
                                            source="feedback")
            syn = body.get("synonym") or {}
            if syn.get("word") and syn.get("canonical"):
                learned = self._t().store.learn_synonym(
                    syn["word"], syn["canonical"])
            elif body.get("corrected_question"):
                learned = _learn_from_correction(
                    self._t().store, body["question"],
                    body["corrected_question"])
        self._send({"status": "ok" if verdict["ok"] else "quarantined",
                    "synonym_learned": learned, **verdict})

    def _post_tenant(self) -> None:
        body = self._body()
        self._send(self.app.tenants.create(body["tenant_id"],
                                           body.get("budgets")), 201)

    def _post_onboarding(self) -> None:
        body = self._body()
        self._send(self.app.onboard(body["tenant_id"], body.get("budgets"),
                                    body.get("golden")), 201)

    def _post_golden(self) -> None:
        body = self._body()
        cases = body.get("golden") or [body]
        self._send([self._t().store.add_golden(
            c["question"], c.get("gold_sql"), c.get("expect", "rows"))
            for c in cases], 201)

    def _post_python_sandbox(self) -> None:
        from ocientai.services.improvements import python_sandbox
        body = self._body()
        self._send(python_sandbox(body.get("expression", ""), body.get("columns", []),
                                  body.get("rows", []),
                                  enabled=bool(self.app.config.improvement_flag("python_sandbox", False))))

    def _post_chart_export(self) -> None:
        from ocientai.services.improvements import chart_export_svg
        body = self._body()
        if body.get("format", "svg") == "svg":
            self._send(chart_export_svg(body.get("columns", []), body.get("rows", []),
                                        body.get("title", "")).encode(),
                       content_type="image/svg+xml")
        else:
            self._send({"columns": body.get("columns", []), "rows": body.get("rows", [])})

    def _post_synonym_proposal(self) -> None:
        body = self._body(); self._send(self._t().store.propose_synonym(body["word"], body["canonical"]), 201)
    def _post_document(self) -> None:
        body = self._body(); self._send(self._t().store.add_document(body.get("title", ""), body.get("text", "")), 201)
    def _post_document_search(self) -> None:
        from ocientai.services.improvements import document_search
        body = self._body(); self._send(document_search(body.get("query", ""), self._t().store.documents()))
    def _post_scheduled_answer(self) -> None:
        body = self._body()
        self._send(self._t().store.schedule_answer(body.get("name", ""), body.get("question", ""),
                   body.get("cron", ""), body.get("channel", "webhook"), body.get("destination", "")), 201)
    def _post_synonym_decide(self) -> None:
        parts = [x for x in self.path.split("/") if x]
        self._send(self._t().store.decide_synonym_proposal(int(parts[2]), parts[3] == "approve"))

    def _post_loadtest(self) -> None:
        from ocientai.services.loadtest import run_loadtest
        body = self._body()
        self._send(run_loadtest(
            self.app, users=int(body.get("users", 20)),
            questions_per_user=int(body.get("questions_per_user", 4)),
            questions=body.get("questions"),
            tenant_id=getattr(self, "_tenant_id", "default")))

    def _post_routes(self) -> dict[str, Callable[[], None]]:
        return {
            "/mcp": self._post_mcp,
            "/api/agent/ask": self._post_agent_ask,
            "/api/chat": self._post_chat,
            "/api/chat/stream": lambda: self._chat_stream(self._body()),
            "/api/export": lambda: self._export(self._body()),
            "/api/history/mine": lambda: self._send(self._t().mine_history()),
            "/api/anomaly-check": self._post_anomaly_check,
            "/api/drift": self._post_drift,
            "/api/active-learning/label": self._post_active_learning_label,
            "/api/voice": self._post_voice,
            "/api/saved-questions": self._post_saved_question,
            "/api/osi/import": self._post_osi_import,
            "/api/feedback": self._post_feedback,
            "/api/tenants": self._post_tenant,
            "/api/onboarding": self._post_onboarding,
            "/api/golden": self._post_golden,
            "/api/accuracy/run": lambda: self._send(self._t().accuracy(run=True)),
            "/api/loadtest": self._post_loadtest,
            "/api/semantic/import": lambda: self._send(self._t().semantic_import(self._body())),
            "/api/synonym-proposals": self._post_synonym_proposal,
            "/api/documents": self._post_document,
            "/api/documents/search": self._post_document_search,
            "/api/scheduled-answers": self._post_scheduled_answer,
            "/api/python-sandbox": self._post_python_sandbox,
            "/api/chart/export": self._post_chart_export,
        }

    def _dispatch(self, exact: dict[str, Callable[[], None]],
                  prefix: tuple[tuple[str, Callable[[], None]], ...]) -> None:
        handler = exact.get(self.path)
        if handler is None:
            handler = next((fn for pfx, fn in prefix
                            if self.path.startswith(pfx)), None)
        if handler is None:
            self._send({"error": "not found", "code": "not_found"}, 404)
        else:
            handler()

    def do_GET(self) -> None:
        def dispatch() -> None:
            self.path = urlparse(self.path).path
            self._dispatch(self._get_routes(),
                           (("/api/canary", self._get_canary),))
        self._handle(dispatch)

    def do_POST(self) -> None:
        def dispatch() -> None:
            self.path = urlparse(self.path).path
            self._dispatch(self._post_routes(), (
                ("/api/run/", self._post_run),
                ("/api/refresh/", self._post_refresh),
                ("/api/history/candidates/", self._post_history_candidate),
                ("/api/synonym-proposals/", self._post_synonym_decide),
            ))
        self._handle(dispatch)

    def do_PUT(self) -> None:
        self.path = urlparse(self.path).path
        self._handle(lambda: self._dispatch(
            {"/api/glossary": lambda: self._send(
                self._t().upsert_term(self._body())),
             "/api/metrics": lambda: self._send(
                self._t().upsert_metric(self._body()))},
            ()))

    def do_OPTIONS(self) -> None:  # CORS preflight, no auth
        self._sent = False
        self._raw_body = None
        try:
            self._read_raw_body()
        except Exception:
            self.close_connection = True
        self._send(b"", 204, extra_headers={
            "Access-Control-Allow-Methods": "GET, POST, PUT, OPTIONS",
            "Access-Control-Allow-Headers":
                "Content-Type, X-API-Key, Authorization, "
                "X-Tenant-Id, X-Tenant-Key",
            "Access-Control-Max-Age": "86400"})

    def do_HEAD(self) -> None:
        self._sent = False
        self._raw_body = None
        self._tenant_id = "default"
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                self._send(STATIC.read_bytes(), content_type="text/html",
                           head_only=True)
            elif path == "/api/health":
                self._send(self.app.health(), head_only=True)
            elif path == "/api/ready":
                ready = self.app.readiness()
                self._send(ready, 200 if ready["ready"] else 503,
                           head_only=True)
            else:
                self._send({"error": "not found", "code": "not_found"},
                           404, head_only=True)
        except Exception as exc:
            self._send_error(exc)

    def _method_not_allowed(self) -> None:
        self._handle(lambda: self._send(
            {"error": "method not allowed", "code": "method_not_allowed"},
            405))

    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed

    def _chat_stream(self, body: dict) -> None:
        """Server-Sent Events: status -> result -> done (chunked)."""
        if not self._send_chunked_start(
                200, "text/event-stream",
                {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}):
            return

        def emit(event: str, payload: object) -> bool:
            data = (f"event: {event}\n".encode() + b"data: " + json.dumps(
                payload, default=str, separators=(",", ":")).encode()
                + b"\n\n")
            return self._write_chunk(data)

        try:
            if not emit("status", {"stage": "thinking"}):
                return
            try:
                result = self._t().chat(
                    body.get("question", ""),
                    session_id=body.get("session_id", ""),
                    role=body.get("role"))
                # token deltas for progressive rendering
                # ([scale] stream_tokens); provider-level token
                # streaming: adapters.http_llm stream_sql
                if self.app.config.scale_flag("stream_tokens", True):
                    text = str(result.get("answer") or "")
                    for i in range(0, len(text), 24):
                        if not emit("delta", {"text": text[i:i + 24]}):
                            return
                emit("result", result)
            except Exception as exc:
                payload = error_payload(exc)
                if getattr(exc, "code", None):
                    payload["code"] = exc.code  # type: ignore[attr-defined]
                payload["status"] = int(getattr(exc, "status", 0) or
                                        (400 if isinstance(
                                            exc, ValueError) else 500))
                emit("error", payload)
            emit("done", {})
        finally:
            self._end_chunked()

    def _export(self, body: dict) -> None:
        # Pull the first chunk BEFORE headers: validation/SQL failures
        # are complete JSON errors, never a partial download. The
        # heavy-op semaphore is held inside export_chunks while rows
        # stream cursor -> exporter -> socket.
        content_type, fmt, chunks = self._t().export_chunks(body)
        iterator = iter(chunks)
        first = next(iterator, "")
        if not self._send_chunked_start(200, content_type, {
                "Content-Disposition":
                    f'attachment; filename="ocientai-export.{fmt}"'}):
            return
        try:
            if first and not self._write_chunk(first.encode()):
                return
            for chunk in iterator:
                if not self._write_chunk(chunk.encode()):
                    return
        except Exception:
            log.exception("export stream failed")
            self.close_connection = True
            return
        self._end_chunked()


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """Threading server with a listen backlog that survives bursts and
    a hard cap on handler threads (unbounded threads + keep-alive idle
    connections OOM small instances, killing in-flight responses)."""
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True

    def __init__(self, address, handler, max_threads: int = 16):
        self._thread_slots = threading.BoundedSemaphore(max(4, max_threads))
        super().__init__(address, handler)

    def process_request(self, request, client_address) -> None:
        self._thread_slots.acquire()  # backpressure via listen backlog
        try:
            super().process_request(request, client_address)
        except Exception:
            self._thread_slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._thread_slots.release()


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    """Bind an App (+ its rate limiter) to the table-driven _Handler.

    Serving implies startup repair: if the catalog is missing/
    unprofiled or examples are empty, build them in the background and
    gate readiness/chat until done."""
    app.ensure_startup(background=True)
    return type("Handler", (_Handler,),
                {"app": app,
                 "limiter": security.RateLimiter(app.config.rate_limit_per_minute),
                 "mcp_limiter": security.RateLimiter(int(
                     app.config.mcp_flag("rate_limit_per_minute", 60)))})


def make_server(app: App, host: str, port: int) -> ThreadingHTTPServer:
    return _BoundedThreadingHTTPServer(
        (host, port), make_handler(app),
        max_threads=int(app.config.perf_flag("max_http_threads", 16)))


def serve(config: AppConfig, db_path: str | None, host: str, port: int,
          adapter_name: str | None = None) -> None:
    app = App(config, db_path, adapter_name)
    if config.automation_flag("scheduler_enabled", False):
        from ocientai.services.automation import build_scheduler
        app.scheduler = build_scheduler(app).start()
    server = make_server(app, host, port)  # binds first, then startup
    print(f"OcientAI on http://{host}:{port} (adapter={app.adapter.name}, "
          f"llm={config.llm.provider}/{config.llm.model})")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
