"""Structured stdlib logging. Config: [logging] level/format or OA_LOG_LEVEL.
Never log secrets/PII: use redact() for user text."""
import logging, re, sys
from ocientai.core.util import env_get
_SECRET = re.compile(r"(api[_-]?key|password|passwd|token|secret|authorization)\s*[:=]\s*(?:Bearer\s+)?\S+", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
def redact(text: str) -> str:
    return _EMAIL.sub("***@***", _SECRET.sub(r"\1=***", str(text)))[:500]
def get_logger(name: str) -> logging.Logger:
    return logging.getLogger("ocientai." + name.removeprefix("ocientai."))
def setup_logging(level: str | None = None, fmt: str | None = None) -> None:
    level = (level or env_get("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stderr)
    fmt = fmt or env_get("LOG_FORMAT", "")
    handler.setFormatter(JsonFormatter() if fmt == "json" else
                         logging.Formatter(
                             fmt or "%(asctime)s %(levelname)s "
                                    "%(name)s %(message)s"))
    root = logging.getLogger("ocientai")
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level, logging.INFO))
    root.propagate = False

import json as _json
import time as _time


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts, level, logger, msg + extra fields
    (tenant_id, event, latency_ms, operation, intent, ...)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": _time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         _time.gmtime(record.created)),
                   "level": record.levelname, "logger": record.name,
                   "msg": redact(record.getMessage())}
        for field in ("tenant_id", "event", "latency_ms", "operation",
                      "intent", "rows", "confidence"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        return _json.dumps(payload, default=str)


def log_event(logger: logging.Logger, event: str, tenant_id: str = "",
              latency_ms: float | None = None, **fields) -> None:
    """Structured event log; never logs raw question text/secrets."""
    extra = {"event": event, "tenant_id": tenant_id}
    if latency_ms is not None:
        extra["latency_ms"] = round(latency_ms, 2)
    extra.update({k: v for k, v in fields.items()
                  if k in ("operation", "intent", "rows", "confidence")})
    logger.info(event, extra=extra)
