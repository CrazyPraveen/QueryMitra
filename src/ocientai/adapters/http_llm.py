"""Ollama and OpenAI-compatible (vLLM/llama.cpp/LM Studio) LLM adapters.

Stdlib urllib only. Provider/model/base_url all come from config.
"""
import json
import os
import urllib.request

from ocientai.adapters.llm_common import parse_structured
from ocientai.config import LlmConfig
from ocientai.domain.models import SqlResult
from ocientai.core.util import env_get


def _post(url: str, payload: dict, timeout: int, headers: dict | None = None) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class OllamaProvider:
    def __init__(self, config: LlmConfig):
        self.config = config

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        body = _post(f"{self.config.base_url}/api/chat", {
            "model": self.config.model, "stream": False, "format": "json",
            "options": {"temperature": self.config.temperature,
                        "num_predict": self.config.max_tokens},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}],
        }, self.config.timeout_seconds)
        return parse_structured(body["message"]["content"])

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        body = _post(f"{self.config.base_url}/api/chat", {
            "model": self.config.model, "stream": False,
            "options": {"temperature": self.config.temperature, "num_predict": 128},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}],
        }, self.config.timeout_seconds)
        return body["message"]["content"].strip()


class OpenAiCompatibleProvider:
    def __init__(self, config: LlmConfig):
        self.config = config

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        headers = {}
        api_key = env_get("LLM_API_KEY")  # optional; local servers need none
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = _post(f"{self.config.base_url}/v1/chat/completions", {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}],
        }, self.config.timeout_seconds, headers)
        return parse_structured(body["choices"][0]["message"]["content"])

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        headers = {}
        api_key = env_get("LLM_API_KEY", "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = _post(f"{self.config.base_url}/v1/chat/completions", {
            "model": self.config.model, "temperature": self.config.temperature,
            "max_tokens": 128,
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}],
        }, self.config.timeout_seconds, headers)
        return body["choices"][0]["message"]["content"].strip()


def make_llm_provider(config: LlmConfig):
    """Factory: config selects the provider; callers never branch on names."""
    from ocientai.adapters.mock_llm import MockLlmProvider
    providers = {"ollama": OllamaProvider, "openai_compatible": OpenAiCompatibleProvider,
                 "vllm": OpenAiCompatibleProvider, "mock": lambda _c: MockLlmProvider()}
    return providers[config.provider](config)
