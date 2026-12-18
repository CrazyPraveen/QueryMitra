"""Shared helpers (deduplicated from services/API/CLI)."""
import hashlib, json, time
from datetime import datetime, timezone
def now_iso() -> str: return datetime.now(timezone.utc).isoformat()
def elapsed_ms(started: float) -> int: return round((time.time() - started) * 1000)
def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))
def content_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()
def safe_json_loads(text: str, default=None):
    try: return json.loads(text)
    except (ValueError, TypeError): return default
def error_payload(exc: Exception) -> dict:
    from querymitra.core.errors import QueryMitraError
    return {"error": str(exc), "code": getattr(exc, "code", "internal_error")
            if isinstance(exc, QueryMitraError) else "internal_error"}
