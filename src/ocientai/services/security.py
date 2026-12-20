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
    """Token bucket: capacity = per-minute budget, refills continuously."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(client, (float(self.per_minute), now))
            tokens = min(float(self.per_minute),
                         tokens + (now - last) * self.per_minute
                         / tune("security", "rate_window_seconds", 60.0))
            if tokens < 1.0:
                self._buckets[client] = (tokens, now)
                return False
            self._buckets[client] = (tokens - 1.0, now)
            return True
