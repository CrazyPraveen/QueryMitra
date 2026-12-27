"""Ollama and OpenAI-compatible (vLLM/llama.cpp/LM Studio) LLM adapters.

Stdlib urllib only. Provider/model/base_url all come from config.

Token streaming: ``stream_text`` / ``stream_sql`` yield text chunks as
they arrive (Ollama NDJSON lines, OpenAI-compatible SSE ``data:``
deltas). ``stream_sql`` yields fragments of the strict-JSON response --
accumulate them and pass the joined string to ``parse_structured`` for
the same validated :class:`SqlResult` as ``generate_sql``. If a
streaming request fails before the first chunk (older server, proxy
without streaming, ...), it falls back to the non-streaming call and
yields the whole response as one chunk; a failure mid-stream is
re-raised rather than silently duplicating already-yielded text.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import asdict, replace
from typing import Any

from ocientai.adapters.llm_common import parse_structured
from ocientai.config import LlmConfig, normalize_llm_base_url
from ocientai.core.logging_setup import get_logger
from ocientai.core.util import env_get
from ocientai.domain.models import SqlResult

log = get_logger("adapter.http_llm")

# Some hosted providers sit behind a CDN/WAF that rejects the default
# ``Python-urllib/x.y`` user agent with HTTP 403 before the request
# ever reaches the API (observed with Groq from a cloud host, where
# the same key/URL works from curl). Identify as the application.
_USER_AGENT = "OcientAI/1.0"

_SECRET_RE = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._\-]+"
    r"|\b(?:gsk|sk|sk-proj|xai)-[A-Za-z0-9._\-]{8,}"
    r"|\bAIza[A-Za-z0-9._\-]{8,}")


def _redact(text: str) -> str:
    """Strip anything credential-shaped from provider error text."""
    cleaned = _SECRET_RE.sub(
        lambda m: (m.group(1) + "[redacted]") if m.group(1) else "[redacted]",
        text or "")
    key = (env_get("LLM_API_KEY") or "").strip()
    if key:
        cleaned = cleaned.replace(key, "[redacted]")
    return cleaned


def _provider_error(exc: urllib.error.HTTPError) -> RuntimeError:
    """Surface the provider's error body (status + message/code)
    instead of urllib's bare ``HTTP Error 403: Forbidden`` — without
    the body a 403 (bad key vs WAF block vs model not allowed) is
    undiagnosable. Body is capped and credential-redacted."""
    try:
        raw = exc.read(4096) if hasattr(exc, "read") else b""
    except Exception:
        raw = b""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    detail = ""
    try:
        body = json.loads(text) if text.strip() else {}
    except ValueError:
        body = {}
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            detail = str(error.get("message") or "")
            code = error.get("code") or error.get("type")
            if code:
                detail = f"{detail} (code: {code})" if detail else str(code)
        elif error:
            detail = str(error)
        elif body.get("message"):
            detail = str(body["message"])
    if not detail:
        # Non-JSON body (e.g. a CDN/WAF block page): keep a short,
        # tag-stripped excerpt so the block is recognisable as such.
        detail = re.sub(r"<[^>]+>", " ", text)
        detail = re.sub(r"\s+", " ", detail).strip()[:300]
    detail = _redact(detail).strip()
    message = f"LLM provider HTTP {exc.code}"
    if detail:
        message += f": {detail}"
    return RuntimeError(message)


def _request(url: str, payload: dict, headers: dict | None) -> urllib.request.Request:
    return urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Accept": "application/json",
                 "User-Agent": _USER_AGENT, **(headers or {})})


def _post(url: str, payload: dict, timeout: int, headers: dict | None = None) -> dict:
    try:
        with urllib.request.urlopen(_request(url, payload, headers),
                                    timeout=timeout) as response:
            from ocientai.services.tuning import tune
            cap = max(65536, int(tune(
                "performance", "provider_response_max_bytes", 2 * 1024 * 1024)))
            raw = response.read(cap + 1)
            if len(raw) > cap:
                raise RuntimeError(
                    f"LLM provider response exceeds {cap} byte cap")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        raise _provider_error(exc) from None


def _post_stream(url: str, payload: dict, timeout: int,
                 headers: dict | None = None) -> Iterator[str]:
    """POST and yield decoded response lines as they arrive."""
    request = _request(url, payload, {
        "Accept": "application/x-ndjson, text/event-stream",
        **(headers or {})})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise _provider_error(exc) from None
    with response:
        from ocientai.services.tuning import tune
        cap = max(65536, int(tune(
            "performance", "provider_response_max_bytes", 2 * 1024 * 1024)))
        seen = 0
        for raw in response:
            seen += len(raw) if isinstance(raw, (bytes, str)) else 0
            if seen > cap * 8:  # streams legitimately exceed one reply
                raise RuntimeError("LLM provider stream exceeds byte cap")
            line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
            if line.strip():
                yield line


def parse_ollama_stream(lines: Iterable[str]) -> Iterator[str]:
    """Content chunks from Ollama ``/api/chat`` NDJSON stream lines."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
        except ValueError:
            log.warning("ollama stream: skipping non-JSON line %r", line[:120])
            continue
        if body.get("error"):
            raise RuntimeError(f"ollama stream error: {body['error']}")
        chunk = (body.get("message") or {}).get("content") or ""
        if chunk:
            yield chunk
        if body.get("done"):
            return


def parse_openai_sse_stream(lines: Iterable[str]) -> Iterator[str]:
    """Content chunks from OpenAI-compatible SSE ``data:`` delta lines."""
    for line in lines:
        line = line.strip()
        if not line or line.startswith(":"):  # blank / SSE comment (keepalive)
            continue
        if not line.startswith("data:"):
            log.debug("openai stream: ignoring non-data line %r", line[:120])
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            return
        try:
            body = json.loads(data)
        except ValueError:
            log.warning("openai stream: skipping non-JSON data %r", data[:120])
            continue
        if body.get("error"):
            raise RuntimeError(f"openai-compatible stream error: {body['error']}")
        choices = body.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        chunk = delta.get("content") or ""
        if chunk:
            yield chunk


def _sql_result_json(result: SqlResult) -> str:
    """Serialise a SqlResult back to the strict-JSON wire shape."""
    payload: dict[str, Any] = asdict(result)
    payload["intent"] = result.intent.value
    return json.dumps(payload)


def _with_fallback(chunks: Iterator[str], fallback: Any,
                   label: str) -> Iterator[str]:
    """Yield stream chunks; on failure before any chunk, yield fallback().

    ``fallback`` returns the full text. Mid-stream failures propagate so
    callers never see duplicated prefixes.
    """
    emitted = False
    try:
        for chunk in chunks:
            emitted = True
            yield chunk
    except Exception as exc:
        if emitted:
            log.warning("%s stream failed mid-stream: %s", label, exc)
            raise
        log.warning("%s streaming unavailable (%s); "
                    "falling back to non-streaming call", label, exc)
        yield fallback()
        return
    if not emitted:  # stream opened but produced nothing: treat as broken
        log.warning("%s stream produced no chunks; "
                    "falling back to non-streaming call", label)
        yield fallback()


class OllamaProvider:
    def __init__(self, config: LlmConfig):
        self.config = replace(
            config, base_url=normalize_llm_base_url("ollama", config.base_url))

    def _payload(self, system_prompt: str, user_prompt: str, *,
                 stream: bool, structured: bool,
                 max_tokens: int | None = None) -> dict:
        payload: dict[str, Any] = {
            "model": self.config.model, "stream": stream,
            "options": {"temperature": self.config.temperature,
                        "num_predict": max_tokens or self.config.max_tokens},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}],
        }
        if structured:
            payload["format"] = "json"
        return payload

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        body = _post(f"{self.config.base_url}/api/chat",
                     self._payload(system_prompt, user_prompt,
                                   stream=False, structured=True),
                     self.config.timeout_seconds)
        return parse_structured(body["message"]["content"])

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        body = _post(f"{self.config.base_url}/api/chat",
                     self._payload(system_prompt, user_prompt,
                                   stream=False, structured=False, max_tokens=128),
                     self.config.timeout_seconds)
        return body["message"]["content"].strip()

    def stream_text(self, system_prompt: str, user_prompt: str,
                    max_tokens: int | None = None) -> Iterator[str]:
        """Yield answer text token-by-token (fallback: one whole chunk)."""
        lines = _post_stream(
            f"{self.config.base_url}/api/chat",
            self._payload(system_prompt, user_prompt, stream=True,
                          structured=False, max_tokens=max_tokens or 128),
            self.config.timeout_seconds)
        yield from _with_fallback(
            parse_ollama_stream(lines),
            lambda: self.generate_text(system_prompt, user_prompt),
            "ollama")

    def stream_sql(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield strict-JSON fragments; join + ``parse_structured`` them."""
        lines = _post_stream(
            f"{self.config.base_url}/api/chat",
            self._payload(system_prompt, user_prompt, stream=True,
                          structured=True),
            self.config.timeout_seconds)
        yield from _with_fallback(
            parse_ollama_stream(lines),
            lambda: _sql_result_json(
                self.generate_sql(system_prompt, user_prompt)),
            "ollama")


class OpenAiCompatibleProvider:
    def __init__(self, config: LlmConfig):
        # Accept the base_url forms provider docs publish
        # (https://api.groq.com/openai/v1) as well as the bare host /
        # path prefix; the /v1/chat/completions suffix is added here.
        self.config = replace(
            config,
            base_url=normalize_llm_base_url(
                "openai_compatible", config.base_url),
            model=str(config.model).strip())

    @property
    def _endpoint(self) -> str:
        return f"{self.config.base_url}/v1/chat/completions"

    @staticmethod
    def _headers() -> dict:
        headers = {}
        # optional; local servers need none. Strip whitespace/quotes
        # a dashboard paste may add — either makes the key invalid.
        api_key = (env_get("LLM_API_KEY") or "").strip().strip('"').strip("'").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _payload(self, system_prompt: str, user_prompt: str, *,
                 stream: bool, structured: bool,
                 max_tokens: int | None = None) -> dict:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            "stream": stream,
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}],
        }
        if structured:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        body = _post(self._endpoint,
                     self._payload(system_prompt, user_prompt,
                                   stream=False, structured=True),
                     self.config.timeout_seconds, self._headers())
        return parse_structured(body["choices"][0]["message"]["content"])

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        body = _post(self._endpoint,
                     self._payload(system_prompt, user_prompt,
                                   stream=False, structured=False, max_tokens=128),
                     self.config.timeout_seconds, self._headers())
        return body["choices"][0]["message"]["content"].strip()

    def stream_text(self, system_prompt: str, user_prompt: str,
                    max_tokens: int | None = None) -> Iterator[str]:
        """Yield answer text token-by-token (fallback: one whole chunk)."""
        lines = _post_stream(
            self._endpoint,
            self._payload(system_prompt, user_prompt, stream=True,
                          structured=False, max_tokens=max_tokens or 128),
            self.config.timeout_seconds, self._headers())
        yield from _with_fallback(
            parse_openai_sse_stream(lines),
            lambda: self.generate_text(system_prompt, user_prompt),
            "openai-compatible")

    def stream_sql(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield strict-JSON fragments; join + ``parse_structured`` them."""
        lines = _post_stream(
            self._endpoint,
            self._payload(system_prompt, user_prompt, stream=True,
                          structured=True),
            self.config.timeout_seconds, self._headers())
        yield from _with_fallback(
            parse_openai_sse_stream(lines),
            lambda: _sql_result_json(
                self.generate_sql(system_prompt, user_prompt)),
            "openai-compatible")


def make_llm_provider(config: LlmConfig):
    """Factory: config selects the provider; callers never branch on names."""
    from ocientai.adapters.mock_llm import MockLlmProvider
    providers = {"ollama": OllamaProvider, "openai_compatible": OpenAiCompatibleProvider,
                 "vllm": OpenAiCompatibleProvider, "mock": lambda _c: MockLlmProvider()}
    return providers[config.provider](config)
