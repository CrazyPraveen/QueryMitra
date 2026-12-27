"""API-key auth + per-client rate limiting (config-driven, stdlib only).

Auth: when an API key is configured (config [security] api_key or OA_API_KEY
env), every /api/* route except /api/health requires header `X-API-Key: <key>`
or `Authorization: Bearer <key>`. Empty key = open, for local development only.
Rate limit: token bucket per client key, `rate_limit_per_minute` (0 disables).
"""
import hmac
import threading
import time

from ocientai.services.tuning import tune


def check_api_key(configured: str, provided: str | None) -> bool:
    if not configured:
        return True  # local-dev open mode
    if not provided:
        return False
    return hmac.compare_digest(configured, provided)


def extract_api_key(headers) -> str | None:
    key = headers.get("X-API-Key")
    if key:
        return key
    auth = headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


class RateLimiter:
    """Token bucket: capacity = per-minute budget, refills continuously.

    Buckets are TTL-pruned and count-capped: public-IP churn must not
    grow this dict forever (slow-leak OOM class on small instances).
    Caps are config-driven ([security] in tuning.toml)."""

    def __init__(self, per_minute: int, max_buckets: int | None = None,
                 ttl_seconds: float | None = None):
        self.per_minute = per_minute
        self.max_buckets = max(16, int(max_buckets if max_buckets is not None
            else tune("security", "rate_limiter_max_buckets", 4096)))
        self.ttl_seconds = float(ttl_seconds if ttl_seconds is not None
            else tune("security", "rate_limiter_ttl_seconds", 600.0))
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._last_prune = 0.0

    def _prune(self, now: float) -> None:
        # amortised: full scan at most once per prune interval, plus
        # hard cap eviction of least-recently-seen buckets
        if now - self._last_prune >= min(60.0, max(1.0, self.ttl_seconds / 10)):
            self._last_prune = now
            stale = [k for k, (_t, last) in self._buckets.items()
                     if now - last > self.ttl_seconds]
            for k in stale:
                del self._buckets[k]
        while len(self._buckets) > self.max_buckets:
            oldest = min(self._buckets, key=lambda k: self._buckets[k][1])
            del self._buckets[oldest]

    def allow(self, client: str, now: float | None = None) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(client, (float(self.per_minute), now))
            tokens = min(float(self.per_minute),
                         tokens + (now - last) * self.per_minute
                         / tune("security", "rate_window_seconds", 60.0))
            allowed = tokens >= 1.0
            self._buckets[client] = (tokens - 1.0 if allowed else tokens, now)
            self._prune(now)
            return allowed
