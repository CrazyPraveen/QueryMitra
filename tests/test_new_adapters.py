"""Db2 / SQL Server / MongoDB adapter tests with fakes (no live DBs)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from querymitra.adapters.factory import make_db_adapter
from querymitra.adapters.generic_dbapi import GenericDbApiAdapter
from querymitra.adapters.mongo_db import (MongoAdapter, infer_columns,
                                          translate_sql, validate_pipeline)
from querymitra.services.guardrails import apply_limit
from querymitra.services.pipeline import generate_glossary
from test_adapters import FakeConn


def _generic(name, script):
    conn = FakeConn(script)
    return GenericDbApiAdapter(name, connect=lambda: conn), conn


# --- Db2 ---------------------------------------------------------------------
DB2_SCRIPT = [
    ("syscat.columns", [("SHOP", "CUSTOMERS", "CUSTOMER_ID", "INTEGER", "N"),
                        ("SHOP", "CUSTOMERS", "CITY", "VARCHAR", "Y"),
                        ("SHOP", "ORDERS", "ORDER_ID", "BIGINT", "N"),
                        ("SHOP", "ORDERS", "CUSTOMER_ID", "INTEGER", "Y")], None),
    ("syscat.references", [("ORDERS", "CUSTOMER_ID", "CUSTOMERS", "CUSTOMER_ID")], None),
    ("syscat.keycoluse k", [("CUSTOMERS", "CUSTOMER_ID"), ("ORDERS", "ORDER_ID")], None),
    ("syscat.indexes", [("ORDERS", "IX_ORD_CUST", "+CUSTOMER_ID")], None),
]


def test_db2_catalog_from_syscat():
    adapter, _ = _generic("db2", DB2_SCRIPT)
    assert adapter.dialect == "db2"
    catalog = adapter.fetch_catalog()
    assert [t.name for t in catalog.tables] == ["CUSTOMERS", "ORDERS"]
    assert catalog.table("CUSTOMERS").columns[0].is_primary_key is True
    assert catalog.joins[0].source == "declared"
    assert catalog.table("ORDERS").indexes[0]["name"] == "IX_ORD_CUST"


def test_db2_profile_fetch_first():
    script = [("COUNT(*) FROM", [(50,)], None),
              ("COUNT(DISTINCT", [(3, 0, "a", "z")], None),
              ("SELECT DISTINCT", [("web",), ("store",)], None),
              ('SELECT "STATUS" FROM', [("web",)], None)]
    adapter, conn = _generic("db2", script)
    profile = adapter.profile_table("ORDERS", 100, columns=["STATUS"])
    assert profile["columns"]["STATUS"]["distinct_values"] == ["web", "store"]
    assert any("FETCH FIRST 500 ROWS ONLY" in q for q in conn._cursor.executed)


# --- SQL Server ----------------------------------------------------------------
MSSQL_SCRIPT = [
    ("information_schema.columns ORDER BY",
     [("dbo", "customers", "customer_id", "int", "NO"),
      ("dbo", "customers", "city", "nvarchar", "YES"),
      ("sys", "objects", "object_id", "int", "NO")], None),   # system: skipped
    ("PRIMARY KEY", [("customers", "customer_id")], None),
    ("FOREIGN KEY", [], None),
    ("sys.indexes", [("customers", "IX_city", "city")], None),
]


def test_sqlserver_catalog_and_alias():
    adapter, _ = _generic("mssql", MSSQL_SCRIPT)
    assert adapter.name == "sqlserver" and adapter.dialect == "tsql"
    catalog = adapter.fetch_catalog()
    assert [t.name for t in catalog.tables] == ["customers"]
    assert catalog.table("customers").indexes[0]["name"] == "IX_city"
    assert adapter._q("weird]name") == "[weird]]name]"


def test_sqlserver_profile_top_and_brackets():
    script = [("COUNT(*) FROM [orders]", [(10,)], None),
              ("COUNT(DISTINCT [status])", [(2, 1, "a", "b")], None),
              ("SELECT TOP 500 DISTINCT [status]", [("done",)], None),
              ("SELECT TOP 5 [status]", [("done",)], None)]
    adapter, _ = _generic("sqlserver", script)
    profile = adapter.profile_table("orders", 100, columns=["status"])
    assert profile["columns"]["status"]["null_pct"] == 10.0


def test_guardrail_limit_per_dialect():
    assert apply_limit("SELECT a FROM t", 10, "tsql") == "SELECT TOP 10 a FROM t"
    assert apply_limit("SELECT DISTINCT a FROM t", 10, "tsql") \
        == "SELECT DISTINCT TOP 10 a FROM t"
    assert apply_limit("SELECT TOP 5 a FROM t", 10, "tsql") == "SELECT TOP 5 a FROM t"
    assert apply_limit("SELECT a FROM t", 10, "db2") \
        == "SELECT a FROM t FETCH FIRST 10 ROWS ONLY"
    assert apply_limit("SELECT a FROM t FETCH FIRST 3 ROWS ONLY", 10, "db2") \
        .endswith("FETCH FIRST 3 ROWS ONLY")
    assert apply_limit("SELECT a FROM t", 10) == "SELECT a FROM t LIMIT 10"


# --- MongoDB -------------------------------------------------------------------
DOCS = [
    {"_id": 1, "name": "Asha", "city": "Chennai", "total_amount": 1200.5,
     "status": "delivered", "address": {"city": "Chennai", "pin": "600001"},
     "tags": ["vip"]},
    {"_id": 2, "name": "Ravi", "city": "Madurai", "total_amount": 800,
     "status": "pending", "address": {"city": "Madurai", "pin": "625001"}},
    {"_id": 3, "name": "Meena", "city": "Chennai", "total_amount": 2000,
     "status": "delivered"},
]


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs
        self.pipelines = []

    def aggregate(self, pipeline, maxTimeMS=None):
        self.pipelines.append(pipeline)
        if pipeline and "$sample" in pipeline[0]:
            return list(self.docs)
        # emulate $match/$group/$sort/$limit/$project for the test queries
        rows = list(self.docs)
        for stage in pipeline:
            if "$match" in stage:
                rows = [d for d in rows if all(
                    d.get(k) == v if not isinstance(v, dict)
                    else d.get(k) is not None and d[k] > v.get("$gt", -1e18)
                    for k, v in stage["$match"].items())]
            elif "$group" in stage:
                groups = {}
                for d in rows:
                    key = d.get(stage["$group"]["_id"].lstrip("$")) \
                        if stage["$group"]["_id"] else None
                    g = groups.setdefault(key, {"_id": key})
                    for alias, expr in stage["$group"].items():
                        if alias == "_id":
                            continue
                        op, val = next(iter(expr.items()))
                        add = 1 if val == 1 else d.get(val.lstrip("$"), 0)
                        g[alias] = g.get(alias, 0) + add if op == "$sum" else add
                rows = list(groups.values())
            elif "$project" in stage:
                rows = [{k: (d.get("_id") if v == "$_id" else d.get(k))
                         for k, v in stage["$project"].items() if k != "_id"}
                        for d in rows]
            elif "$sort" in stage:
                (field, direction), = stage["$sort"].items()
                rows.sort(key=lambda d: d.get(field) or 0, reverse=direction < 0)
            elif "$limit" in stage:
                rows = rows[:stage["$limit"]]
        return rows

    def estimated_document_count(self):
        return len(self.docs)

    def count_documents(self, _filter):
        return len(self.docs)


class FakeDb:
    def __init__(self):
        self.collections = {"orders": FakeCollection(DOCS),
                            "system.indexes": FakeCollection([])}

    def list_collection_names(self):
        return list(self.collections)

    def __getitem__(self, name):
        return self.collections[name]


def _mongo():
    db = FakeDb()
    return MongoAdapter(database="shop", connect=lambda: db), db


def test_mongo_schema_inference_nested_and_types():
    cols = {c.name: c for c in infer_columns(DOCS)}
    assert cols["_id"].is_primary_key is True
    assert cols["address.city"].data_type == "string"
    assert cols["address.city"].nullable is True        # missing in doc 3
    assert cols["tags"].data_type == "array<string>"
    assert "double" in cols["total_amount"].data_type


def test_mongo_catalog_profile_glossary():
    adapter, _db = _mongo()
    catalog = adapter.fetch_catalog()
    assert [t.name for t in catalog.tables] == ["orders"]   # system.* skipped
    assert catalog.tables[0].kind == "collection"
    profile = adapter.profile_table("orders", 100)
    assert profile["row_count"] == 3
    assert sorted(profile["columns"]["city"]["distinct_values"]) == ["Chennai", "Madurai"]
    terms = {t.term for t in generate_glossary(catalog)}
    assert "order" in terms and "total total amount" in terms   # metric generated


def test_mongo_sql_translation_and_execution():
    collection, pipeline = translate_sql(
        "SELECT city, SUM(total_amount) AS revenue FROM orders "
        "WHERE status = 'delivered' GROUP BY city ORDER BY revenue DESC LIMIT 5")
    assert collection == "orders"
    assert pipeline[0] == {"$match": {"status": "delivered"}}
    assert {"$group": {"_id": "$city", "revenue": {"$sum": "$total_amount"}}} in pipeline
    adapter, _db = _mongo()
    columns, rows = adapter.execute_readonly(
        "SELECT city, SUM(total_amount) AS revenue FROM orders "
        "WHERE status = 'delivered' GROUP BY city ORDER BY revenue DESC", 100, 30)
    assert columns == ["city", "revenue"]
    assert rows == [("Chennai", 3200.5)]
    columns, rows = adapter.execute_readonly("SELECT COUNT(*) AS total FROM orders", 100, 30)
    assert rows == [(3,)]


def test_mongo_pipeline_allowlist():
    assert validate_pipeline([{"$match": {}}, {"$limit": 5}])
    for bad in ([{"$out": "x"}], [{"$merge": {}}], [{"$match": {}, "$limit": 1}]):
        try:
            validate_pipeline(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    adapter, _db = _mongo()
    try:
        adapter.execute_readonly('orders:[{"$out": "evil"}]', 10, 5)
        raise AssertionError("accepted $out")
    except ValueError:
        pass


def test_factory_selects_new_adapters():
    assert make_db_adapter("mongodb").name == "mongodb"
    assert make_db_adapter("mongo").dialect == "mongodb"
    assert make_db_adapter("db2").dialect == "db2"
    assert make_db_adapter("sqlserver").dialect == "tsql"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("new adapter tests passed")
