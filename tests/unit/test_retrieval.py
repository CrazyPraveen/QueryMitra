import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests, sample_catalog
from ocientai.domain.catalog import Catalog, GlossaryTerm
from ocientai.services import retrieval as r

CAT = sample_catalog()
GLOSSARY = [GlossaryTerm("revenue", "money", synonyms=["sales", "income"],
                         maps_to="orders.total_amount")]


def test_tokenize_stopwords_underscores_case():
    assert r.tokenize("How many Customers_by City?") == ["customers", "city"]
    assert r.tokenize("the a an of in by for to") == []
    assert r.tokenize("") == []
    assert r.tokenize("order_ts 2026") == ["order", "ts", "2026"]


def test_bm25_ranks_relevant_document_first():
    bm = r.BM25(["customers city segment", "orders status amount",
                 "products category price"])
    scores = bm.scores("orders amount")
    assert scores[1] > scores[0] and scores[1] > scores[2]
    assert bm.scores("frobnicate") == [0.0, 0.0, 0.0]
    assert r.BM25([]).scores("x") == []
    assert len(r.BM25(["a b", "c"]).scores("a")) == 2


def test_link_schema_picks_relevant_and_completes_joins():
    chosen = r.link_schema("how many customers by city", CAT, GLOSSARY, top_k=8)
    assert chosen[0].name == "customers"
    chosen = r.link_schema("revenue by status", CAT, GLOSSARY, top_k=8)
    names = [t.name for t in chosen]
    assert "orders" in names
    # join-path completion: orders chosen -> customers pulled in
    assert "customers" in names
    assert r.link_schema("anything", Catalog(), []) == []
    # no match at all still returns one table (never empty for generation)
    assert len(r.link_schema("zzqqxx", CAT, [], top_k=8)) >= 1
    assert len(r.link_schema("customers orders products", CAT, [], top_k=1)) == 1


def test_link_schema_with_fake_embedder_and_failing_embedder():
    class FakeEmbedder:
        def embed(self, texts):
            # first text is query; make doc 2 (products) most similar
            return [[1.0, 0.0]] + [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]][:len(texts) - 1]
    chosen = r.link_schema("frobnicate", CAT, [], top_k=8, embedder=FakeEmbedder())
    assert chosen[0].name == "products"

    class BrokenEmbedder:
        def embed(self, texts):
            return None
    chosen = r.link_schema("customers city", CAT, [], embedder=BrokenEmbedder())
    assert chosen[0].name == "customers"  # BM25 fallback


def test_ground_values_matches_distinct_values():
    hits = r.ground_values("customers in Chennai with completed orders",
                           CAT.tables)
    pairs = {(h["table"], h["column"], h["value"]) for h in hits}
    assert ("customers", "city", "Chennai") in pairs
    assert ("orders", "status", "completed") in pairs
    assert r.ground_values("nothing relevant here", CAT.tables) == []
    assert r.ground_values("Chennai", []) == []


def test_retrieve_examples_reranks_and_filters():
    examples = [{"question": "how many customers by city", "sql": "SELECT 1"},
                {"question": "orders by status", "sql": "SELECT 2"},
                {"question": "products by category", "sql": "SELECT 3"}]
    got = r.retrieve_examples("customers in each city", examples, top_k=2)
    assert got and got[0]["sql"] == "SELECT 1" and len(got) <= 2
    assert r.retrieve_examples("frobnicate zanzibar", examples) == []
    assert r.retrieve_examples("customers", []) == []


def test_schema_prompt_contains_tables_joins_glossary():
    prompt = r.schema_prompt(CAT.tables, CAT, GLOSSARY)
    assert "TABLE customers" in prompt and "customer_id INTEGER PK" in prompt
    assert "values=Chennai|Mumbai" in prompt
    assert "JOIN orders.customer_id = customers.customer_id" in prompt
    assert "GLOSSARY revenue = orders.total_amount" in prompt
    # join lines only when both sides present
    only_orders = r.schema_prompt([CAT.table("orders")], CAT, [])
    assert "JOIN" not in only_orders
    cat = sample_catalog()
    cat.table("orders").time_key = "order_ts"
    cat.table("orders").clustering_key = ["customer_id"]
    prompt = r.schema_prompt([cat.table("orders")], cat, [])
    assert "TimeKey=order_ts" in prompt and "ClusteringKey=customer_id" in prompt


if __name__ == "__main__":
    run_tests(globals())


def test_retrieve_examples_diversity_and_budget():
    examples = ([{"question": f"orders revenue status {i}", "sql": "SELECT 1",
                  "table": "orders"} for i in range(8)]
                + [{"question": "customers city revenue", "sql": "SELECT 2",
                    "table": "customers"},
                   {"question": "products category revenue", "sql": "SELECT 3",
                    "table": "products"}])
    got = r.retrieve_examples("orders revenue status", examples, top_k=8)
    from collections import Counter
    assert Counter(e["table"] for e in got)["orders"] <= 3
    tight = r.retrieve_examples("orders revenue status", examples,
                                top_k=8, token_budget=12)
    assert len(tight) < len(got)
