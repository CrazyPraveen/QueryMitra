import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, raises, run_tests
from ocientai.adapters import mongo_db as mongo


def test_type_name_and_flatten():
    assert mongo._type_name(None) == "null"
    assert mongo._type_name(True) == "boolean"  # bool before int
    assert mongo._type_name(3) == "int" and mongo._type_name(3.5) == "double"
    assert mongo._type_name("x") == "string"
    assert mongo._type_name([1, 2]) == "array<int>"
    assert mongo._type_name([]) == "array<mixed>"
    assert mongo._type_name({"a": 1}) == "object"
    flat = mongo._flatten({"a": {"b": 1}, "c": 2})
    assert flat == {"a": {"b": 1}, "a.b": 1, "c": 2}


def test_infer_columns_nested_types_nullability_pk():
    docs = [{"_id": 1, "city": "Chennai", "address": {"pin": "600001"},
             "amount": 10.5},
            {"_id": 2, "city": "Mumbai", "amount": 20}]
    cols = {c.name: c for c in mongo.infer_columns(docs)}
    assert cols["_id"].is_primary_key and not cols["_id"].nullable
    assert "address.pin" in cols and cols["address.pin"].nullable is True
    assert cols["city"].data_type == "string"
    assert set(cols["amount"].data_type.split("|")) == {"double", "int"}
    assert mongo.infer_columns([]) == []


def test_literal_parsing():
    assert mongo._literal("'Chennai'") == "Chennai"
    assert mongo._literal("'it''s'") == "it's"
    assert mongo._literal("42") == 42 and mongo._literal("4.5") == 4.5
    assert mongo._literal("true") is True and mongo._literal("NULL") is None
    assert mongo._literal("bare") == "bare"


def test_translate_sql_groupby_aggregate_where_order_limit():
    coll, pipe = mongo.translate_sql(
        "SELECT status, SUM(total_amount) AS revenue FROM orders "
        "WHERE channel = 'app' AND total_amount > 100 "
        "GROUP BY status ORDER BY revenue DESC LIMIT 5")
    assert coll == "orders"
    assert pipe[0] == {"$match": {"channel": "app",
                                  "total_amount": {"$gt": 100}}}
    group = next(s["$group"] for s in pipe if "$group" in s)
    assert group["_id"] == "$status" and group["revenue"] == {"$sum": "$total_amount"}
    assert {"$sort": {"revenue": -1}} in pipe
    assert {"$limit": 5} in pipe


def test_translate_sql_count_plain_and_operators():
    coll, pipe = mongo.translate_sql("SELECT COUNT(*) AS total FROM customers")
    group = next(s["$group"] for s in pipe if "$group" in s)
    assert group["_id"] is None and group["total"] == {"$sum": 1}
    coll, pipe = mongo.translate_sql(
        "SELECT city, segment FROM customers WHERE segment != 'retail'")
    assert {"$match": {"segment": {"$ne": "retail"}}} in pipe
    assert {"$project": {"city": 1, "segment": 1}} in pipe
    coll, pipe = mongo.translate_sql("SELECT * FROM db.orders")
    assert coll == "orders" and pipe == []
    with raises(ValueError, "unsupported"):
        mongo.translate_sql("DELETE FROM orders")
    with raises(ValueError, "unsupported WHERE"):
        mongo.translate_sql("SELECT a FROM t WHERE a BETWEEN 1 AND 2")


def test_validate_pipeline_readonly_allowlist():
    assert mongo.validate_pipeline([{"$match": {}}, {"$limit": 5}])
    for bad in ([], "nope", [{"$out": "x"}], [{"$merge": {}}],
                [{"$match": {}, "$limit": 1}], ["not-a-dict"]):
        with raises(ValueError):
            mongo.validate_pipeline(bad)


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs
        self.pipelines = []
    def aggregate(self, pipeline, maxTimeMS=None):
        self.pipelines.append(pipeline)
        if pipeline and "$sample" in pipeline[0]:
            return list(self.docs[:pipeline[0]["$sample"]["size"]])
        return [{"status": "completed", "total": 3},
                {"status": "pending", "total": 1}]
    def find(self):
        docs = self.docs
        class _Cursor:
            def limit(self, n):
                return docs[:n]
        return _Cursor()
    def estimated_document_count(self):
        return len(self.docs)
    def count_documents(self, _filter):
        return len(self.docs)


class FakeDb:
    def __init__(self):
        self.collections = {
            "orders": FakeCollection([
                {"_id": 1, "status": "completed", "total_amount": 10.0},
                {"_id": 2, "status": "pending", "total_amount": 20.0}]),
            "system.indexes": FakeCollection([]),
        }
    def list_collection_names(self):
        return list(self.collections)
    def __getitem__(self, name):
        return self.collections[name]


def _adapter():
    db = FakeDb()
    return mongo.MongoAdapter(database="shop", connect=lambda: db), db


def test_mongo_fetch_catalog_skips_system_collections():
    adapter, _ = _adapter()
    cat = adapter.fetch_catalog()
    assert cat.adapter == "mongodb"
    assert [t.name for t in cat.tables] == ["orders"]
    orders = cat.tables[0]
    assert orders.kind == "collection" and orders.row_count == 2
    assert orders.column("status") is not None


def test_mongo_profile_and_execute():
    adapter, db = _adapter()
    profile = adapter.profile_table("orders", sample_rows=100)
    assert profile["row_count"] == 2
    assert profile["columns"]["status"]["distinct_count"] == 2
    assert profile["columns"]["total_amount"]["max_value"] == 20.0
    cols, rows = adapter.execute_readonly(
        "SELECT status, COUNT(*) AS total FROM orders GROUP BY status", 10, 30)
    assert cols == ["status", "total"] and rows[0] == ("completed", 3)
    # a $limit stage is appended when the translation has none
    assert any("$limit" in s for s in db["orders"].pipelines[-1])
    # raw JSON pipeline form
    cols, rows = adapter.execute_readonly(
        'orders:[{"$match": {"status": "completed"}}, {"$limit": 1}]', 10, 30)
    assert rows
    with raises(ValueError, "prefix"):
        adapter.execute_readonly('[{"$match": {}}]', 10, 30)
    with raises(ValueError, "not read-only"):
        adapter.execute_readonly('orders:[{"$out": "evil"}]', 10, 30)


def test_mongo_missing_dsn_error():
    with env(OA_DB_DSN=None, OA_DB_NAME=None):
        with raises(RuntimeError, "OA_DB_DSN"):
            mongo.MongoAdapter().fetch_catalog()


if __name__ == "__main__":
    run_tests(globals())
