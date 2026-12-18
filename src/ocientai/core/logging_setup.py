"""Structured stdlib logging. Config: [logging] level/format or OA_LOG_LEVEL.
Never log secrets/PII: use redact() for user text."""
import logging, os, re, sys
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
    handler.setFormatter(logging.Formatter(
        fmt or "%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger("ocientai")
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level, logging.INFO))
    root.propagate = False
