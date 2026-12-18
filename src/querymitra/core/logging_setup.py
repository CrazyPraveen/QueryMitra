"""Structured stdlib logging. Config: [logging] level/format or QM_LOG_LEVEL.
Never log secrets/PII: use redact() for user text."""
import logging, os, re, sys
_SECRET = re.compile(r"(?i)(password|api[_-]?key|token|secret)\s*[:=]\s*\S+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
def redact(text: str) -> str:
    return _EMAIL.sub("***@***", _SECRET.sub(r"\1=***", str(text)))[:500]
def get_logger(name: str) -> logging.Logger:
    return logging.getLogger("querymitra." + name.removeprefix("querymitra."))
def setup_logging(level: str | None = None, fmt: str | None = None) -> None:
    level = (level or os.environ.get("QM_LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(
        fmt or "%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger("querymitra")
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level, logging.INFO))
    root.propagate = False
