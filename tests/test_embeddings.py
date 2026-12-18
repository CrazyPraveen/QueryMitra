"""Embeddings/hybrid retrieval tests with a deterministic fake embedder."""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.adapters.embeddings import blend, cosine, dense_scores, make_embedder
from querymitra.config import load_config
from querymitra.domain.catalog import Catalog, Column, Table
from querymitra.services import retrieval

ROOT = Path(__file__).parents[1]
VOCAB = ["orders", "revenue", "customers", "city", "products", "price", "events"]


class FakeEmbedder:
    """Bag-of-words vectors over a fixed vocab — deterministic, offline."""

    def embed(self, texts):
        return [[float(t.lower().count(w)) for w in VOCAB] for t in texts]


class BrokenEmbedder:
    def embed(self, texts):
        return None


def _catalog():
    def table(name, cols):
        return Table(name=name, columns=[Column(name=c) for c in cols])
    return Catalog(database="demo", adapter="sqlite", joins=[], tables=[
        table("orders", ["order_id", "revenue"]),
        table("customers", ["customer_id", "city"]),
        table("products", ["product_id", "price"]),
    ])


def test_cosine_and_blend():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert blend([1.0, 2.0], None) == [1.0, 2.0]           # BM25 fallback
    blended = blend([0.0, 10.0], [1.0, 0.0], dense_weight=0.5)
    assert blended == [0.5, 0.5]


def test_dense_scores_failure_falls_back():
    assert dense_scores(None, "q", ["orders"]) is None
    assert dense_scores(BrokenEmbedder(), "q", ["orders"]) is None
    scores = dense_scores(FakeEmbedder(), "orders revenue", ["orders revenue", "city"])
    assert scores[0] > scores[1]


def test_hybrid_schema_linking_and_rerank():
    catalog = _catalog()
    tables = retrieval.link_schema("revenue from orders", catalog, [],
                                   top_k=2, embedder=FakeEmbedder())
    assert tables[0].name == "orders"
    # broken embedder must not break linking (BM25 fallback)
    tables = retrieval.link_schema("customers by city", catalog, [],
                                   top_k=2, embedder=BrokenEmbedder())
    assert tables[0].name == "customers"
    examples = [{"question": "products by price", "sql": "SELECT 1"},
                {"question": "orders revenue total", "sql": "SELECT 2"}]
    got = retrieval.retrieve_examples("revenue orders", examples, top_k=1,
                                      embedder=FakeEmbedder())
    assert got[0]["sql"] == "SELECT 2"


def test_make_embedder_config_gate():
    config = load_config(ROOT / "config" / "app.toml")
    assert make_embedder(config) is None                    # disabled by default
    enabled = replace(config, embeddings_enabled=True)
    assert make_embedder(enabled) is not None


if __name__ == "__main__":
    test_cosine_and_blend()
    test_dense_scores_failure_falls_back()
    test_hybrid_schema_linking_and_rerank()
    test_make_embedder_config_gate()
    print("embedding tests passed")
