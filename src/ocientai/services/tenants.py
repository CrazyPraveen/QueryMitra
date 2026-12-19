"""Multi-tenancy: registry, hashed tenant keys, rate/cost budgets.

Isolation model: each tenant gets its OWN metadata store file
(``Store(path, tenant_id=...)`` -> ``<stem>.<tenant><suffix>``), so
catalog, glossary, metrics, few-shot examples, semantic cache,
question log, feedback and golden questions are physically separate
per business. Nothing learned from one tenant can leak into another
tenant's prompt, cache or suggestions. The registry (tenant ids,
hashed keys, budgets, usage counters) lives in its own SQLite file
next to the base store.

Auth: ``X-Tenant-Id`` + ``X-Tenant-Key`` headers. Keys are returned
once at creation and stored only as SHA-256 hashes. Requests without
a tenant header use the legacy ``default`` tenant (single-business
deployments keep working); once a tenant id is supplied its key must
match or the request is rejected.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from ocientai.core.logging_setup import get_logger

log = get_logger("tenants")

TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")
DEFAULT_TENANT = "default"

DEFAULT_BUDGETS = {
    "rate_per_minute": 600,        # questions/minute/tenant (0 = unlimited)
    "daily_questions": 0,          # 0 = unlimited
    "daily_tokens": 0,             # estimated LLM tokens/day (0 = unlimited)
    "daily_cost_usd": 0.0,         # estimated spend/day (0 = unlimited)
    "cost_per_1k_tokens_usd": 0.0,  # for cost estimation; mock = 0
}


class TenantError(Exception):
    status = 403


class BudgetExceeded(TenantError):
    status = 429


def validate_tenant_id(tenant_id: str) -> str:
    tid = (tenant_id or "").strip().lower()
    if not TENANT_ID_RE.match(tid):
        raise TenantError(
            "tenant id must be 2-63 chars of [a-z0-9_-] starting alphanumeric")
    return tid


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class TenantRegistry:
    """Tenant ids, hashed keys, budgets and usage counters (SQLite)."""

    def __init__(self, base_store_path: str):
        if base_store_path == ":memory:":
            self.path = ":memory:"
        else:
            p = Path(base_store_path)
            self.path = str(p.with_name(p.stem + ".tenants" + (p.suffix or ".db")))
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._main_conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS tenants (
            id TEXT PRIMARY KEY, key_hash TEXT, budgets TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS usage (
            tenant_id TEXT, day TEXT, minute TEXT, questions INTEGER DEFAULT 0,
            tokens INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0,
            PRIMARY KEY (tenant_id, day, minute));
        """)
        self.conn.commit()

    @property
    def conn(self):
        if self.path == ":memory:":
            return self._main_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
        return conn

    # --- CRUD ---------------------------------------------------------
    def create(self, tenant_id: str, budgets: dict | None = None) -> dict:
        tid = validate_tenant_id(tenant_id)
        merged = {**DEFAULT_BUDGETS, **(budgets or {})}
        key = "oa_" + secrets.token_urlsafe(24)
        with self._lock:
            try:
                self.conn.execute(
                    "INSERT INTO tenants (id, key_hash, budgets) VALUES (?,?,?)",
                    (tid, _hash_key(key), json.dumps(merged)))
                self.conn.commit()
            except sqlite3.IntegrityError:
                raise TenantError(f"tenant already exists: {tid}") from None
        log.info("tenant created id=%s", tid)
        return {"tenant_id": tid, "api_key": key, "budgets": merged,
                "note": "api_key shown once; store it securely"}

    def get(self, tenant_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT id, budgets, created_at FROM tenants WHERE id=?",
            (tenant_id,)).fetchone()
        if not row:
            return None
        return {"tenant_id": row[0], "budgets": json.loads(row[1] or "{}"),
                "created_at": row[2]}

    def list(self) -> list[dict]:
        return [self.get(r[0]) for r in
                self.conn.execute("SELECT id FROM tenants ORDER BY id")]

    def authenticate(self, tenant_id: str | None,
                     tenant_key: str | None) -> str:
        """Resolve request tenant. No header -> default tenant; a supplied
        tenant id MUST present its matching key."""
        if not tenant_id:
            return DEFAULT_TENANT
        tid = validate_tenant_id(tenant_id)
        if tid == DEFAULT_TENANT:
            return tid
        row = self.conn.execute(
            "SELECT key_hash FROM tenants WHERE id=?", (tid,)).fetchone()
        if not row:
            raise TenantError(f"unknown tenant: {tid}")
        if not tenant_key or not secrets.compare_digest(
                _hash_key(tenant_key), row[0]):
            raise TenantError("invalid tenant key")
        return tid

    def budgets(self, tenant_id: str) -> dict:
        tenant = self.get(tenant_id)
        return {**DEFAULT_BUDGETS, **(tenant["budgets"] if tenant else {})}

    # --- usage + budget enforcement ------------------------------------
    def _usage(self, tenant_id: str, day: str,
               minute: str | None = None) -> tuple[int, int, float]:
        if minute is None:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(questions),0), COALESCE(SUM(tokens),0),"
                " COALESCE(SUM(cost_usd),0) FROM usage"
                " WHERE tenant_id=? AND day=?", (tenant_id, day)).fetchone()
        else:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(questions),0), COALESCE(SUM(tokens),0),"
                " COALESCE(SUM(cost_usd),0) FROM usage"
                " WHERE tenant_id=? AND day=? AND minute=?",
                (tenant_id, day, minute)).fetchone()
        return int(row[0]), int(row[1]), float(row[2])

    def check_budget(self, tenant_id: str, now: float | None = None) -> None:
        """Raise BudgetExceeded BEFORE work when a cap is already hit."""
        budgets = self.budgets(tenant_id)
        now = time.time() if now is None else now
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        minute = time.strftime("%H:%M", time.gmtime(now))
        rate = int(budgets.get("rate_per_minute") or 0)
        if rate:
            q, _, _ = self._usage(tenant_id, day, minute)
            if q >= rate:
                raise BudgetExceeded(
                    f"tenant rate limit exceeded ({rate}/minute)")
        dq, dt, dc = self._usage(tenant_id, day)
        if budgets.get("daily_questions") and dq >= int(budgets["daily_questions"]):
            raise BudgetExceeded("tenant daily question budget exceeded")
        if budgets.get("daily_tokens") and dt >= int(budgets["daily_tokens"]):
            raise BudgetExceeded("tenant daily token budget exceeded")
        if budgets.get("daily_cost_usd") and dc >= float(budgets["daily_cost_usd"]):
            raise BudgetExceeded("tenant daily cost budget exceeded")

    def record_usage(self, tenant_id: str, tokens: int = 0,
                     now: float | None = None) -> dict:
        budgets = self.budgets(tenant_id)
        cost = tokens / 1000.0 * float(budgets.get("cost_per_1k_tokens_usd") or 0)
        now = time.time() if now is None else now
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        minute = time.strftime("%H:%M", time.gmtime(now))
        with self._lock:
            self.conn.execute(
                "INSERT INTO usage (tenant_id, day, minute, questions, tokens,"
                " cost_usd) VALUES (?,?,?,1,?,?)"
                " ON CONFLICT(tenant_id, day, minute) DO UPDATE SET"
                " questions=questions+1, tokens=tokens+excluded.tokens,"
                " cost_usd=cost_usd+excluded.cost_usd",
                (tenant_id, day, minute, int(tokens), cost))
            self.conn.commit()
        return self.usage_summary(tenant_id, now=now)

    def usage_summary(self, tenant_id: str,
                      now: float | None = None) -> dict:
        now = time.time() if now is None else now
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        q, t, c = self._usage(tenant_id, day)
        return {"tenant_id": tenant_id, "day": day, "questions": q,
                "tokens": t, "cost_usd": round(c, 6),
                "budgets": self.budgets(tenant_id)}
