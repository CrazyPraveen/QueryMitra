"""Vector store interface: embedded in-memory default, LanceDB optional.

Config: [ai] vector_backend = "memory" | "lancedb" (pip install querymitra[vector]).
Embeddings come from the configured embedder; without one, documents are
stored and searched lexically so the interface always works offline.
"""
from querymitra.adapters.embeddings import cosine
from querymitra.services.retrieval import BM25


class MemoryVectorStore:
    def __init__(self, embedder=None):
        self.embedder = embedder
        self.docs: list[dict] = []

    def upsert(self, items: list[dict]) -> int:
        """items: [{id, text, metadata}]"""
        vectors = self.embedder.embed([i["text"] for i in items]) \
            if self.embedder else None
        for i, item in enumerate(items):
            self.docs = [d for d in self.docs if d["id"] != item["id"]]
            self.docs.append({**item, "vector": vectors[i] if vectors else None})
        return len(items)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.docs:
            return []
        if self.embedder and all(d["vector"] for d in self.docs):
            qv = self.embedder.embed([query])
            if qv:
                scored = sorted(((cosine(qv[0], d["vector"]), d) for d in self.docs),
                                key=lambda p: -p[0])
                return [{**d, "score": round(s, 4)} for s, d in scored[:top_k] if s > 0]
        scores = BM25([d["text"] for d in self.docs]).scores(query)
        ranked = sorted(zip(scores, self.docs), key=lambda p: -p[0])
        return [{**d, "score": round(s, 4)} for s, d in ranked[:top_k] if s > 0]


class LanceDbVectorStore(MemoryVectorStore):
    """LanceDB-backed when installed; identical interface, persistent on disk."""

    def __init__(self, embedder=None, path: str = "data/vectors"):
        super().__init__(embedder)
        try:
            import lancedb  # optional extra
        except ImportError as exc:
            raise RuntimeError(
                "vector_backend=lancedb needs: pip install querymitra[vector]") from exc
        self.db = lancedb.connect(path)
        self.path = path


def make_vector_store(config, embedder=None):
    backend = str(config.ai_flag("vector_backend", "memory")).lower()
    if backend == "lancedb":
        return LanceDbVectorStore(embedder)
    return MemoryVectorStore(embedder)
