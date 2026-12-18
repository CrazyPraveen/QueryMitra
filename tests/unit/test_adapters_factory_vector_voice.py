import sys, sqlite3, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, make_config, raises, run_tests
from ocientai.adapters import embeddings as emb
from ocientai.adapters.factory import make_db_adapter
from ocientai.adapters.federation import FederatedAdapter
from ocientai.adapters.generic_dbapi import GenericDbApiAdapter
from ocientai.adapters.mongo_db import MongoAdapter
from ocientai.adapters.sqlite_db import SqliteAdapter
from ocientai.adapters.vector_store import (MemoryVectorStore,
                                             make_vector_store)
from ocientai.adapters.voice import MockStt, MockTts, make_voice


def test_factory_selects_adapter_and_env_override():
    with env(OA_DB_ADAPTER=None, OA_DB_NAME=None):
        assert isinstance(make_db_adapter("sqlite", "/tmp/x.db"), SqliteAdapter)
        assert isinstance(make_db_adapter("duckdb", "/tmp/x.db"), SqliteAdapter)
        assert isinstance(make_db_adapter("mongodb"), MongoAdapter)
        assert isinstance(make_db_adapter("mongo"), MongoAdapter)
        pg = make_db_adapter("postgres")
        assert isinstance(pg, GenericDbApiAdapter) and pg.name == "postgres"
        assert make_db_adapter("mssql").name == "sqlserver"
    with env(OA_DB_ADAPTER="sqlite", OA_DB_PATH="/tmp/env.db"):
        adapter = make_db_adapter("postgres")  # env wins over argument
        assert isinstance(adapter, SqliteAdapter) and adapter.path == "/tmp/env.db"
    with raises(ValueError, "unsupported"):
        with env(OA_DB_ADAPTER=None):
            make_db_adapter("cassandra")


def test_embeddings_cosine_blend_dense_fallback():
    assert emb.cosine([1, 0], [1, 0]) == 1.0
    assert emb.cosine([1, 0], [0, 1]) == 0.0
    assert emb.cosine([0, 0], [1, 1]) == 0.0
    assert emb.blend([1.0, 2.0], None) == [1.0, 2.0]  # BM25 only
    blended = emb.blend([0.0, 10.0], [10.0, 0.0])
    assert blended == [0.5, 0.5]
    assert emb.dense_scores(None, "q", ["doc"]) is None
    assert emb.dense_scores(object(), "q", []) is None

    class Fake:
        def embed(self, texts):
            return [[1.0, 0.0]] + [[1.0, 0.0], [0.0, 1.0]][:len(texts) - 1]
    assert emb.dense_scores(Fake(), "q", ["a", "b"]) == [1.0, 0.0]

    class Broken:
        def embed(self, texts):
            return None
    assert emb.dense_scores(Broken(), "q", ["a"]) is None


def test_make_embedder_config_gate_and_http_shapes():
    cfg = make_config()
    assert emb.make_embedder(cfg) is None  # disabled by default
    object.__setattr__(cfg, "embeddings_enabled", True)
    object.__setattr__(cfg, "embeddings_provider", "ollama")
    ollama = emb.make_embedder(cfg)
    assert isinstance(ollama, emb.OllamaEmbedder)
    ollama._post = lambda path, payload: {"embeddings": [[1.0], [2.0]]}
    assert ollama.embed(["a", "b"]) == [[1.0], [2.0]]
    ollama._post = lambda path, payload: {"embeddings": [[1.0]]}  # wrong count
    assert ollama.embed(["a", "b"]) is None
    ollama._post = lambda path, payload: None  # endpoint down
    assert ollama.embed(["a"]) is None
    object.__setattr__(cfg, "embeddings_provider", "openai_compatible")
    openai = emb.make_embedder(cfg)
    assert isinstance(openai, emb.OpenAICompatibleEmbedder)
    openai._post = lambda path, payload: {"data": [
        {"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    assert openai.embed(["a", "b"]) == [[1.0], [2.0]]  # reordered by index


def test_vector_store_lexical_and_dense_and_upsert_replace():
    store = MemoryVectorStore()
    assert store.search("anything") == []
    assert store.upsert([{"id": "1", "text": "customers in Chennai"},
                         {"id": "2", "text": "orders by status"}]) == 2
    hits = store.search("customers Chennai")
    assert hits and hits[0]["id"] == "1" and hits[0]["score"] > 0
    store.upsert([{"id": "1", "text": "products by category"}])  # replace
    assert len(store.docs) == 2
    assert store.search("customers Chennai") == [] or \
        store.search("customers Chennai")[0]["id"] != "1"

    class FakeEmbedder:
        def embed(self, texts):
            vectors = {"alpha": [1.0, 0.0], "beta": [0.0, 1.0]}
            return [vectors.get(t, [1.0, 0.0]) for t in texts]
    dense = MemoryVectorStore(embedder=FakeEmbedder())
    dense.upsert([{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}])
    hits = dense.search("alpha", top_k=1)
    assert hits[0]["id"] == "a"


def test_make_vector_store_backend_selection():
    cfg = make_config()
    assert isinstance(make_vector_store(cfg), MemoryVectorStore)
    object.__setattr__(cfg, "ai", {**(cfg.ai or {}),
                                   "vector_backend": "lancedb"})
    try:
        store = make_vector_store(cfg)
        assert store is not None  # lancedb installed in this env
    except RuntimeError as exc:
        assert "lancedb" in str(exc)  # helpful install message otherwise


def test_voice_mock_and_config_gate():
    assert MockStt().transcribe(b"  how many customers? ") == "how many customers?"
    assert MockTts().synthesise("hello", "ta") == "[tts:ta] hello".encode()
    cfg = make_config()
    object.__setattr__(cfg, "ai", {**(cfg.ai or {}), "voice_enabled": False})
    assert make_voice(cfg) == (None, None)
    object.__setattr__(cfg, "ai", {**cfg.ai, "voice_enabled": True,
                                   "stt_provider": "mock"})
    stt, tts = make_voice(cfg)
    assert isinstance(stt, MockStt) and isinstance(tts, MockTts)


def test_federation_sqlite_attach_fallback():
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for alias, rows in (("sales", [(1, "app")]), ("crm", [(1, "Chennai")])):
            path = str(Path(tmp) / f"{alias}.db")
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, label TEXT)")
            conn.executemany("INSERT INTO t VALUES (?,?)", rows)
            conn.commit(); conn.close()
            paths[alias] = path
        fed = FederatedAdapter(paths)
        cols, rows = fed.execute_readonly(
            "SELECT s.label, c.label FROM sales.t s JOIN crm.t c ON s.id = c.id",
            10, 30)
        assert rows == [("app", "Chennai")]
        cat = fed.fetch_catalog()
        assert {t.schema for t in cat.tables} == {"sales", "crm"}
        with raises(ValueError):  # guardrails apply to federated queries too
            fed.execute_readonly("DELETE FROM sales.t", 10, 30)


if __name__ == "__main__":
    run_tests(globals())
