"""Shared helpers (deduplicated from services/API/CLI)."""
import hashlib, json, os, time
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
    from ocientai.core.errors import OcientAIError
    return {"error": str(exc), "code": getattr(exc, "code", "internal_error")
            if isinstance(exc, OcientAIError) else "internal_error"}

def env_get(suffix: str, default=None):
    """OA_<suffix> primary; legacy QM_<suffix> fallback (pre-rename)."""
    if f"OA_{suffix}" in os.environ: return os.environ[f"OA_{suffix}"]
    return os.environ.get(f"QM_{suffix}", default)
def env_get_name(name: str, default=None):
    """Like env_get but takes a full OA_/QM_ variable name."""
    if name.startswith("OA_"): return env_get(name[3:], default)
    if name.startswith("QM_"): return env_get(name[3:], default)
    return os.environ.get(name, default)
