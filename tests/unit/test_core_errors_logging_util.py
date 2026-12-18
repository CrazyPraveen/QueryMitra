import sys, logging, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, run_tests
from ocientai.core import (AdapterError, ConfigError, ExecutionError,
                             GenerationError, GuardrailError, NotFoundError,
                             OcientAIError, get_logger, redact, setup_logging)
from ocientai.core.util import (clamp, content_hash, elapsed_ms, error_payload,
                                  now_iso, safe_json_loads)


def test_error_hierarchy_and_codes():
    cases = [(ConfigError, "config_error"), (AdapterError, "adapter_error"),
             (GuardrailError, "guardrail_error"),
             (GenerationError, "generation_error"),
             (ExecutionError, "execution_error"), (NotFoundError, "not_found")]
    for cls, code in cases:
        exc = cls("boom")
        assert isinstance(exc, OcientAIError) and isinstance(exc, Exception)
        assert exc.code == code and str(exc) == "boom"
    assert OcientAIError("x").code == "ocientai_error"
    try:
        raise GuardrailError("blocked")
    except OcientAIError as exc:  # boundary catch works
        assert exc.code == "guardrail_error"


def test_redact_hides_emails_and_secrets_and_truncates():
    out = redact("mail me at praveen@example.com please")
    assert "praveen@example.com" not in out and "***@***" in out
    for text in ("api_key=abc123", "password: hunter2", "token = xyz",
                 "secret=shh", "Authorization=Bearer abc"):
        red = redact(text)
        assert "***" in red, text
        for leaked in ("abc123", "hunter2", "xyz", "shh"):
            assert leaked not in red
    assert redact("plain text") == "plain text"
    assert len(redact("x" * 5000)) == 500
    assert redact(12345) == "12345"  # non-str coerced


def test_get_logger_namespacing():
    assert get_logger("chat").name == "ocientai.chat"
    assert get_logger("ocientai.chat").name == "ocientai.chat"
    assert isinstance(get_logger("x"), logging.Logger)


def test_setup_logging_levels_and_env():
    try:
        setup_logging("DEBUG")
        root = logging.getLogger("ocientai")
        assert root.level == logging.DEBUG and root.propagate is False
        assert len(root.handlers) == 1
        setup_logging("not-a-level")  # falls back to INFO, no crash
        assert root.level == logging.INFO
        with env(OA_LOG_LEVEL="warning"):
            setup_logging()
            assert root.level == logging.WARNING
        setup_logging("ERROR", fmt="%(levelname)s %(message)s")
        assert root.level == logging.ERROR
    finally:
        setup_logging("WARNING")  # keep test output quiet


def test_util_clamp_hash_json():
    assert clamp(0.5) == 0.5 and clamp(-1) == 0.0 and clamp(2) == 1.0
    assert clamp(5, 0, 10) == 5 and clamp(-5, 0, 10) == 0
    h = content_hash("a", "b")
    assert h == content_hash("a", "b") and h != content_hash("a", "c")
    assert h != content_hash("ab") and len(h) == 64
    assert safe_json_loads('{"a": 1}') == {"a": 1}
    assert safe_json_loads("not json") is None
    assert safe_json_loads("not json", default=[]) == []
    assert safe_json_loads(None, default="d") == "d"
    assert safe_json_loads("123") == 123


def test_util_time_and_error_payload():
    assert "T" in now_iso() and now_iso().endswith("+00:00")
    assert elapsed_ms(time.time()) >= 0
    assert elapsed_ms(time.time() - 1.0) >= 900
    assert error_payload(GuardrailError("no")) == {
        "error": "no", "code": "guardrail_error"}
    assert error_payload(ValueError("bad")) == {
        "error": "bad", "code": "internal_error"}


if __name__ == "__main__":
    run_tests(globals())
