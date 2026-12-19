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
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from typing import Any

from ocientai.adapters.llm_common import parse_structured
from ocientai.config import LlmConfig
from ocientai.core.logging_setup import get_logger
from ocientai.core.util import env_get
from ocientai.domain.models import SqlResult

log = get_logger("adapter.http_llm")


def _post(url: str, payload: dict, timeout: int, headers: dict | None = None) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _post_stream(url: str, payload: dict, timeout: int,
                 headers: dict | None = None) -> Iterator[str]:
    """POST and yield decoded response lines as they arrive."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Accept": "application/x-ndjson, text/event-stream",
                 **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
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
        self.config = config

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
        self.config = config

    @staticmethod
    def _headers() -> dict:
        headers = {}
        api_key = env_get("LLM_API_KEY")  # optional; local servers need none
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
        body = _post(f"{self.config.base_url}/v1/chat/completions",
                     self._payload(system_prompt, user_prompt,
                                   stream=False, structured=True),
                     self.config.timeout_seconds, self._headers())
        return parse_structured(body["choices"][0]["message"]["content"])

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        body = _post(f"{self.config.base_url}/v1/chat/completions",
                     self._payload(system_prompt, user_prompt,
                                   stream=False, structured=False, max_tokens=128),
                     self.config.timeout_seconds, self._headers())
        return body["choices"][0]["message"]["content"].strip()

    def stream_text(self, system_prompt: str, user_prompt: str,
                    max_tokens: int | None = None) -> Iterator[str]:
        """Yield answer text token-by-token (fallback: one whole chunk)."""
        lines = _post_stream(
            f"{self.config.base_url}/v1/chat/completions",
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
            f"{self.config.base_url}/v1/chat/completions",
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
