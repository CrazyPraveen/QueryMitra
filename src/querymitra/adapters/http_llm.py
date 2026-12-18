"""Ollama and OpenAI-compatible (vLLM/llama.cpp/LM Studio) LLM adapters.

Stdlib urllib only. Provider/model/base_url all come from config.
"""
import json
import os
import urllib.request

from querymitra.adapters.llm_common import parse_structured
from querymitra.config import LlmConfig
from querymitra.domain.models import SqlResult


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


class OpenAiCompatibleProvider:
    def __init__(self, config: LlmConfig):
        self.config = config

    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        headers = {}
        api_key = os.environ.get("QM_LLM_API_KEY")  # optional; local servers need none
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


def make_llm_provider(config: LlmConfig):
    """Factory: config selects the provider; callers never branch on names."""
    from querymitra.adapters.mock_llm import MockLlmProvider
    providers = {"ollama": OllamaProvider, "openai_compatible": OpenAiCompatibleProvider,
                 "vllm": OpenAiCompatibleProvider, "mock": lambda _c: MockLlmProvider()}
    return providers[config.provider](config)
