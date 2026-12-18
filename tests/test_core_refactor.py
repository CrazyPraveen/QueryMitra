import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from querymitra.core import GuardrailError, QueryMitraError, redact, setup_logging
from querymitra.core.util import clamp, content_hash, error_payload, safe_json_loads
from querymitra.cli import build_parser

def test_exception_hierarchy():
    assert issubclass(GuardrailError, QueryMitraError)
    assert error_payload(GuardrailError("no")) == {"error": "no", "code": "guardrail_error"}
    assert error_payload(ValueError("x"))["code"] == "internal_error"

def test_redact_hides_secrets_and_email():
    out = redact("password=hunter2 mail a@b.com")
    assert "hunter2" not in out and "a@b.com" not in out

def test_util_helpers():
    assert clamp(2) == 1.0 and clamp(-1) == 0.0
    assert content_hash("a") == content_hash("a") != content_hash("b")
    assert safe_json_loads("{bad", {"d": 1}) == {"d": 1}

def test_logging_setup_and_cli_parser():
    setup_logging("WARNING")
    assert build_parser().prog == "querymitra"

if __name__ == "__main__":
    test_exception_hierarchy(); test_redact_hides_secrets_and_email()
    test_util_helpers(); test_logging_setup_and_cli_parser()
    print("core refactor tests passed")
