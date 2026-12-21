import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, raises, run_tests
from ocientai.adapters import http_llm
from ocientai.adapters.llm_common import SYSTEM_PROMPT, parse_structured
from ocientai.adapters.mock_llm import MockLlmProvider
from ocientai.config import LlmConfig
from ocientai.domain.models import Intent

CFG = LlmConfig("ollama", "http://localhost:11434", "m:3b", 0.0, 128, 5,
                True, "r:3b")
SCHEMA = ("SCHEMA:\nTABLE customers (customer_id INTEGER PK; city TEXT)\n"
          "TABLE orders (order_id INTEGER PK; status TEXT; total_amount REAL)\n")


def test_parse_structured_valid_and_embedded_json():
    result = parse_structured(json.dumps({
        "intent": "answer", "sql": "SELECT COUNT(*) FROM customers",
        "explanation": "count", "assumptions": ["a"], "chart": None,
        "confidence": 0.9}))
    assert result.intent is Intent.ANSWER and result.confidence == 0.9
    fenced = parse_structured("Here you go:\n```json\n" + json.dumps({
        "intent": "chart", "sql": "SELECT status, COUNT(*) FROM orders",
        "explanation": "", "chart": {"chart_type": "bar", "x": "status",
                                     "y": "total", "title": "t"},
        "confidence": 0.7}) + "\n```")
    assert fenced.intent is Intent.CHART and fenced.chart.x == "status"
    minimal = parse_structured('{"sql": "SELECT 1"}')
    assert minimal.intent is Intent.ANSWER and minimal.confidence == 0.5


def test_parse_structured_rejects_garbage_and_writes():
    with raises(ValueError, "did not return JSON"):
        parse_structured("no json at all")
    with raises((ValueError, json.JSONDecodeError)):
        parse_structured("{not json}")
    with raises(ValueError, "read-only"):
        parse_structured('{"intent": "answer", "sql": "DELETE FROM orders",'
                         ' "confidence": 0.9}')
    with raises(ValueError):
        parse_structured('{"intent": "bogus", "sql": "SELECT 1"}')
    assert "JSON" in SYSTEM_PROMPT and "SELECT" in SYSTEM_PROMPT


def test_mock_llm_intents_and_shapes():
    mock = MockLlmProvider()
    count = mock.generate_sql("sys", SCHEMA + "\nQUESTION: how many customers?")
    assert count.sql == "SELECT COUNT(*) AS total FROM customers"
    grouped = mock.generate_sql("sys", SCHEMA + "\nQUESTION: orders revenue by status")
    assert "SUM(total_amount)" in grouped.sql and "GROUP BY status" in grouped.sql
    chart = mock.generate_sql("sys", SCHEMA + "\nQUESTION: chart orders by status")
    assert chart.intent is Intent.CHART and chart.chart is not None
    sql_only = mock.generate_sql(
        "sys", SCHEMA + "\nQUESTION: give me sql for how many orders")
    assert sql_only.intent is Intent.SQL_ONLY
    clarify = mock.generate_sql("sys", "QUESTION: how many customers?")
    assert clarify.intent is Intent.CLARIFY and clarify.sql is None
    listing = mock.generate_sql("sys", SCHEMA + "\nQUESTION: show customers")
    assert listing.sql.startswith("SELECT customer_id")


def test_ollama_provider_payload_and_parse(monkeypatch=None):
    calls = {}
    original = http_llm._post
    def fake_post(url, payload, timeout, headers=None):
        calls.update(url=url, payload=payload, timeout=timeout)
        return {"message": {"content": json.dumps({
            "intent": "answer", "sql": "SELECT 1", "explanation": "one",
            "confidence": 0.8})}}
    http_llm._post = fake_post
    try:
        provider = http_llm.OllamaProvider(CFG)
        result = provider.generate_sql("sys", "user")
        assert result.sql == "SELECT 1"
        assert calls["url"].endswith("/api/chat")
        assert calls["payload"]["model"] == "m:3b"
        assert calls["payload"]["format"] == "json"  # structured output
        http_llm._post = lambda *a, **k: {"message": {"content": "  hi  "}}
        assert provider.generate_text("sys", "user") == "hi"
    finally:
        http_llm._post = original


def test_openai_compatible_provider_and_auth_header():
    calls = {}
    original = http_llm._post
    def fake_post(url, payload, timeout, headers=None):
        calls.update(url=url, payload=payload, headers=headers)
        return {"choices": [{"message": {"content": json.dumps({
            "intent": "answer", "sql": "SELECT 2", "confidence": 0.7})}}]}
    http_llm._post = fake_post
    try:
        cfg = LlmConfig("openai_compatible", "http://localhost:8000", "m",
                        0.0, 64, 5, True, "r")
        provider = http_llm.OpenAiCompatibleProvider(cfg)
        with env(OA_LLM_API_KEY="sekret"):
            assert provider.generate_sql("s", "u").sql == "SELECT 2"
        assert calls["url"].endswith("/v1/chat/completions")
        assert calls["headers"]["Authorization"] == "Bearer sekret"
        assert calls["payload"]["response_format"] == {"type": "json_object"}
        with env(OA_LLM_API_KEY=None):
            provider.generate_sql("s", "u")
        assert "Authorization" not in calls["headers"]
    finally:
        http_llm._post = original


def test_openai_base_url_normalisation():
    # Provider docs publish .../openai/v1 (Groq); the adapter appends
    # /v1/chat/completions, so every documented form must land on the
    # same single-/v1 endpoint, path prefix preserved.
    for base in ("https://api.groq.com/openai/v1",
                 "https://api.groq.com/openai/v1/",
                 "https://api.groq.com/openai",
                 "https://api.groq.com/openai/",
                 " https://api.groq.com/openai/v1/chat/completions "):
        cfg = LlmConfig("openai_compatible", base, "m", 0.0, 64, 5, True, "r")
        provider = http_llm.OpenAiCompatibleProvider(cfg)
        assert provider._endpoint == \
            "https://api.groq.com/openai/v1/chat/completions", base
    cfg = LlmConfig("openai_compatible", "http://localhost:8000/v1",
                    "m", 0.0, 64, 5, True, "r")
    assert http_llm.OpenAiCompatibleProvider(cfg)._endpoint == \
        "http://localhost:8000/v1/chat/completions"
    from ocientai.config import normalize_llm_base_url
    assert normalize_llm_base_url("ollama", "http://localhost:11434/") == \
        "http://localhost:11434"


def test_provider_error_body_surfaced_and_redacted():
    import io, urllib.error
    body = json.dumps({"error": {
        "message": "Invalid API Key gsk_abcdef1234567890 Bearer xyz987654321",
        "code": "invalid_api_key"}}).encode()
    exc = urllib.error.HTTPError(
        "https://api.groq.com/openai/v1/chat/completions", 403,
        "Forbidden", {}, io.BytesIO(body))
    with env(OA_LLM_API_KEY="gsk_abcdef1234567890"):
        err = http_llm._provider_error(exc)
    text = str(err)
    assert "HTTP 403" in text and "Invalid API Key" in text
    assert "invalid_api_key" in text
    assert "gsk_" not in text and "xyz987654321" not in text
    # Non-JSON WAF block page: short tag-stripped excerpt, still safe.
    exc = urllib.error.HTTPError(
        "u", 403, "Forbidden", {},
        io.BytesIO(b"<html><title>Attention Required!</title>"
                   b"<body>Cloudflare blocked</body></html>"))
    text = str(http_llm._provider_error(exc))
    assert "HTTP 403" in text and "Cloudflare" in text and "<" not in text


def test_post_sends_app_user_agent_and_raises_provider_error():
    import io, urllib.error, urllib.request
    seen = {}
    original = urllib.request.urlopen
    def fake_urlopen(request, timeout=None):
        seen["ua"] = request.get_header("User-agent")
        seen["auth"] = request.get_header("Authorization")
        raise urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", {},
            io.BytesIO(b'{"error":{"message":"blocked","code":"waf"}}'))
    urllib.request.urlopen = fake_urlopen
    try:
        with env(OA_LLM_API_KEY='  "sekret"  '):
            headers = http_llm.OpenAiCompatibleProvider._headers()
        assert headers["Authorization"] == "Bearer sekret"
        with raises(RuntimeError, "LLM provider HTTP 403: blocked"):
            http_llm._post("https://example.invalid/v1/chat/completions",
                           {}, 5, headers)
        assert seen["ua"] == "OcientAI/1.0"
        assert "Python-urllib" not in (seen["ua"] or "")
    finally:
        urllib.request.urlopen = original


def test_make_llm_provider_factory():
    for provider, cls in (("ollama", http_llm.OllamaProvider),
                          ("openai_compatible", http_llm.OpenAiCompatibleProvider),
                          ("vllm", http_llm.OpenAiCompatibleProvider),
                          ("mock", MockLlmProvider)):
        cfg = LlmConfig(provider, "u", "m", 0.0, 1, 1, True, "r")
        assert isinstance(http_llm.make_llm_provider(cfg), cls)
    with raises(KeyError):
        http_llm.make_llm_provider(LlmConfig("bogus", "u", "m", 0, 1, 1, True, "r"))


if __name__ == "__main__":
    run_tests(globals())
