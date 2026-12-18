"""LLM port: the app depends on this interface, never on a vendor/model."""
from typing import Protocol

from querymitra.domain.models import SqlResult


class LlmProvider(Protocol):
    def generate_sql(self, system_prompt: str, user_prompt: str) -> SqlResult:
        """Return a validated SqlResult. Implementations: Ollama, vLLM,
        any OpenAI-compatible endpoint, or Mock for tests."""
        ...
