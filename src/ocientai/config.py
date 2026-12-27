"""Typed configuration loaded from TOML. Changing model/provider = config only."""
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ocientai.core.util import env_get


@dataclass(frozen=True)
class LlmConfig:
    provider: str
    base_url: str
    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: int
    structured_output: bool
    router_model: str


@dataclass(frozen=True)
class AppConfig:
    llm: LlmConfig
    default_adapter: str
    read_only: bool
    row_limit: int
    distinct_value_cap: int
    self_correction_retries: int
    store_path: str = "data/ocientai.db"
    sample_rows: int = 100000
    store_pii_values: bool = False
    top_k_tables: int = 8
    top_k_examples: int = 8
    examples_per_table: int = 10
    query_timeout_seconds: int = 30
    server_host: str = "127.0.0.1"
    server_port: int = 8765
    embeddings_model: str = "bge-small-en-v1.5"
    embeddings_base_url: str = "http://localhost:11434"
    embeddings_enabled: bool = False
    embeddings_provider: str = "ollama"
    api_key: str = ""
    rate_limit_per_minute: int = 120
    audit_log: bool = True
    finetune: dict | None = None  # raw [finetune] table; training script reads it
    training_loop: dict | None = None  # raw [training_loop] table; retrain loop reads it
    ai: dict | None = None  # raw [ai] table; enhancement layers read it
    history_mining: dict | None = None  # raw [history_mining] table
    scope: dict | None = None  # raw [scope] table; scope guard + question log
    guards: dict | None = None  # raw [guards] table; huge-table protections
    future: dict | None = None  # raw [future] table; FUTURE.md layers (v1.2)
    performance: dict | None = None  # raw [performance] table (v1.4)
    automation: dict | None = None  # raw [automation] table (v1.4)
    scale: dict | None = None  # raw [scale] table (v1.5)
    improvements: dict | None = None  # raw [improvements] table (v1.10)
    mcp: dict | None = None  # raw [mcp] table (v1.15 remote MCP)
    agents: dict | None = None  # raw [agents] table (v1.15 agent layer)
    llm_only: bool = False  # ablation: LLM + schema + guardrails only
                            # ([ablation] llm_only / OA_LLM_ONLY=1)

    def scope_flag(self, name: str, default=True):
        return (self.scope or {}).get(name, default)

    def guard_flag(self, name: str, default=True):
        return (self.guards or {}).get(name, default)

    def ai_flag(self, name: str, default=True):
        return (self.ai or {}).get(name, default)

    def future_flag(self, name: str, default=True):
        return (self.future or {}).get(name, default)

    def perf_flag(self, name: str, default=True):
        return (self.performance or {}).get(name, default)

    def automation_flag(self, name: str, default=True):
        return (self.automation or {}).get(name, default)

    def scale_flag(self, name: str, default=True):
        return (self.scale or {}).get(name, default)

    def improvement_flag(self, name: str, default=True):
        return (self.improvements or {}).get(name, default)

    def mcp_flag(self, name: str, default=True):
        return (self.mcp or {}).get(name, default)

    def agents_flag(self, name: str, default=True):
        return (self.agents or {}).get(name, default)


def normalize_llm_base_url(provider: str, base_url: str) -> str:
    """Canonical LLM base URL.

    OpenAI-compatible adapters append ``/v1/chat/completions``
    themselves, so a configured base ending in ``/v1`` (the form most
    provider docs publish, e.g. Groq ``https://api.groq.com/openai/v1``)
    must have that suffix stripped or the request goes to
    ``.../v1/v1/chat/completions``. A full endpoint pasted as the base
    is likewise reduced to the base. Path prefixes are preserved
    (``https://api.groq.com/openai`` stays as-is). Other providers
    only get whitespace/trailing-slash cleanup.
    """
    url = str(base_url or "").strip().strip('"').strip("'").strip()
    url = url.rstrip("/")
    if provider in ("openai_compatible", "vllm"):
        for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
            if url.lower().endswith(suffix):
                url = url[: -len(suffix)].rstrip("/")
                break
    return url


def llm_only_from_env(default: bool = False) -> bool:
    """OA_LLM_ONLY override: 1/true/yes/on enables, 0/false/no/off
    disables, unset keeps ``default`` (the [ablation] config value).
    Read live so a test/operator flip needs no config edit."""
    raw = env_get("LLM_ONLY", None)
    if raw is None or str(raw).strip() == "":
        return bool(default)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def load_config(path: str | Path = "config/app.toml") -> AppConfig:
    raw = tomllib.loads(Path(path).read_text())
    llm = raw["llm"]
    # Environment overrides config file (12-factor), e.g. OA_LLM_MODEL=qwen2.5-coder:7b
    # (legacy env prefix still honoured as fallback via env_get)
    model = env_get("LLM_MODEL", llm["model"])
    provider = env_get("LLM_PROVIDER", llm["provider"])
    if provider not in ("ollama", "vllm", "openai_compatible", "mock"):
        raise ValueError(f"unknown llm provider: {provider}")
    return AppConfig(
        llm=LlmConfig(
            provider=provider,
            base_url=normalize_llm_base_url(
                provider, env_get("LLM_BASE_URL", llm["base_url"])),
            model=str(model).strip(),
            temperature=float(llm["temperature"]),
            max_tokens=int(llm["max_tokens"]),
            timeout_seconds=int(llm["timeout_seconds"]),
            structured_output=bool(llm["structured_output"]),
            router_model=llm["router"]["model"],
        ),
        default_adapter=raw["database"]["default_adapter"],
        read_only=bool(raw["database"]["read_only"]),
        row_limit=int(raw["database"]["row_limit"]),
        distinct_value_cap=int(raw["profiling"]["distinct_value_cap"]),
        self_correction_retries=int(raw["generation"]["self_correction_retries"]),
        store_path=env_get("STORE_PATH", raw.get("store", {}).get("path", "data/ocientai.db")),
        sample_rows=int(raw["profiling"].get("sample_rows", 100000)),
        store_pii_values=bool(raw["profiling"].get("store_pii_values", False)),
        top_k_tables=int(raw.get("retrieval", {}).get("top_k_tables", 8)),
        top_k_examples=int(raw.get("retrieval", {}).get("top_k_examples", 8)),
        examples_per_table=int(env_get("EXAMPLES_PER_TABLE", raw.get("retrieval", {}).get("examples_per_table", 10))),
        query_timeout_seconds=int(raw["database"].get("query_timeout_seconds", 30)),
        server_host=raw.get("server", {}).get("host", "127.0.0.1"),
        server_port=int(raw.get("server", {}).get("port", 8765)),
        embeddings_model=raw.get("embeddings", {}).get("model", "bge-small-en-v1.5"),
        embeddings_base_url=raw.get("embeddings", {}).get("base_url", "http://localhost:11434"),
        embeddings_enabled=bool(raw.get("embeddings", {}).get("enabled", False)),
        embeddings_provider=raw.get("embeddings", {}).get("provider", "ollama"),
        api_key=env_get("API_KEY", raw.get("security", {}).get("api_key", "")),
        rate_limit_per_minute=int(raw.get("security", {}).get("rate_limit_per_minute", 120)),
        audit_log=bool(raw.get("security", {}).get("audit_log", True)),
        finetune=dict(raw.get("finetune", {})),
        training_loop=dict(raw.get("training_loop", {})),
        ai={**dict(raw.get("ai", {})),
            **({"default_role": env_get("DEFAULT_ROLE", "")}
               if env_get("DEFAULT_ROLE", "") else {})},
        history_mining=dict(raw.get("history_mining", {})),
        scope=dict(raw.get("scope", {})),
        guards=dict(raw.get("guards", {})),
        future=dict(raw.get("future", {})),
        performance=dict(raw.get("performance", {})),
        automation=dict(raw.get("automation", {})),
        scale=dict(raw.get("scale", {})),
        improvements=dict(raw.get("improvements", {})),
        mcp=dict(raw.get("mcp", {})),
        agents=dict(raw.get("agents", {})),
        llm_only=llm_only_from_env(
            bool(raw.get("ablation", {}).get("llm_only", False))),
    )
