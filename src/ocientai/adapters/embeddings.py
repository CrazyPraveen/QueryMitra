"""Embedding adapters (optional, config-gated): Ollama / OpenAI-compatible.

Disabled by default ([embeddings] enabled = false) — BM25 alone is the
lightweight offline default. When enabled, retrieval blends dense cosine
similarity with BM25 and reranks few-shot examples by embedding similarity.
Any failure (endpoint down, bad response) returns None so callers fall back
to BM25 instead of breaking chat.
"""
import json
import math
import urllib.request


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class _HttpEmbedder:
    def __init__(self, base_url: str, model: str, timeout: int | None = None):
        if timeout is None:
            from ocientai.services.tuning import tune
            timeout = tune("adapters", "embeddings_timeout_seconds", 30)
        # Same /v1-suffix normalisation as the chat adapter: paths
        # below already carry /v1, so a documented base ending in
        # /v1 must not double it.
        from ocientai.config import normalize_llm_base_url
        self.base_url = normalize_llm_base_url("openai_compatible", base_url)
        self.model = model
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict | None:
        try:
            req = urllib.request.Request(
                self.base_url + path, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                from ocientai.services.tuning import tune
                cap = max(65536, int(tune(
                    "performance", "provider_response_max_bytes",
                    2 * 1024 * 1024)))
                raw = resp.read(cap + 1)
                if len(raw) > cap:
                    return None
                return json.loads(raw)
        except Exception:
            return None

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        raise NotImplementedError


class OllamaEmbedder(_HttpEmbedder):
    def embed(self, texts):
        data = self._post("/api/embed", {"model": self.model, "input": texts})
        vectors = (data or {}).get("embeddings")
        return vectors if vectors and len(vectors) == len(texts) else None


class OpenAICompatibleEmbedder(_HttpEmbedder):
    def embed(self, texts):
        data = self._post("/v1/embeddings", {"model": self.model, "input": texts})
        items = sorted((data or {}).get("data", []), key=lambda d: d.get("index", 0))
        vectors = [d.get("embedding") for d in items]
        return vectors if len(vectors) == len(texts) and all(vectors) else None


def make_embedder(config):
    """Return an embedder or None (disabled in config)."""
    if not getattr(config, "embeddings_enabled", False):
        return None
    cls = OllamaEmbedder if config.embeddings_provider == "ollama" \
        else OpenAICompatibleEmbedder
    return cls(config.embeddings_base_url, config.embeddings_model)


def embed_batched(embedder, texts: list[str],
                  batch_size: int = 64) -> list[list[float]] | None:
    """Embed in bounded batches (endpoint payload limits, memory)."""
    vectors: list = []
    for start in range(0, len(texts), max(1, batch_size)):
        chunk = embedder.embed(texts[start:start + batch_size])
        if not chunk:
            return None
        vectors.extend(chunk)
    return vectors if len(vectors) == len(texts) else None


def dense_scores(embedder, query: str, documents: list[str]) -> list[float] | None:
    """Cosine similarity of query vs each document, or None on any failure."""
    if embedder is None or not documents:
        return None
    vectors = embed_batched(embedder, [query] + documents,
                            getattr(embedder, "batch_size", 64))
    if not vectors:
        return None
    return [cosine(vectors[0], v) for v in vectors[1:]]


def blend(bm25: list[float], dense: list[float] | None,
          dense_weight: float = 0.5) -> list[float]:
    """Min-max normalise both score sets and blend; BM25-only if no dense."""
    if dense is None:
        return bm25

    def norm(scores):
        lo, hi = min(scores), max(scores)
        return [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in scores]

    sparse, thick = norm(bm25), norm(dense)
    return [(1 - dense_weight) * s + dense_weight * d
            for s, d in zip(sparse, thick)]
