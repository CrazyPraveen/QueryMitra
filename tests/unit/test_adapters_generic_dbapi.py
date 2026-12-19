import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, raises, run_tests
from ocientai.adapters.generic_dbapi import (
    GenericDbApiAdapter, parse_mysql_dsn, parse_postgres_dsn)


class FakeCursor:
    """DB-API fake: answers by matching SQL fragments, records queries."""
    def __init__(self, routes):
        self.routes = routes  # list of (fragment, rows, description)
        self.queries = []
        self._rows, self.description = [], None

    def execute(self, sql):
        self.queries.append(sql)
        for fragment, rows, desc in self.routes:
            if fragment.lower() in sql.lower():
                self._rows = list(rows)
                self.description = desc
                return
        self._rows, self.description = [], None

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchmany(self, n):
        return list(self._rows[:n])


class FakeConn:
    def __init__(self, cursor):
        self._cursor, self.closed = cursor, False
    def cursor(self):
        return self._cursor
    def close(self):
        self.closed = True


def _adapter(name, routes):
    cursor = FakeCursor(routes)
    conn = FakeConn(cursor)
    return GenericDbApiAdapter(name, connect=lambda: conn), cursor, conn


COLUMNS = [("public", "orders", "order_id", "integer", "NO"),
           ("public", "orders", "status", "text", "YES"),
           ("public", "orders", "customer_id", "integer", "YES"),
           ("public", "customers", "customer_id", "integer", "NO"),
           ("information_schema", "tables", "table_name", "text", "YES")]


def test_aliases_dialects_and_unsupported():
    assert GenericDbApiAdapter("mssql").name == "sqlserver"
    assert GenericDbApiAdapter("MSSQL").dialect == "tsql"
    assert GenericDbApiAdapter("ibm_db2").dialect == "db2"
    assert GenericDbApiAdapter("postgres").dialect == "postgres"
    assert GenericDbApiAdapter("mysql").dialect == "mysql"
    assert GenericDbApiAdapter("ocient").dialect == "ansi"
    with raises(ValueError, "unsupported adapter"):
        GenericDbApiAdapter("cassandra")


def test_identifier_quoting_per_dialect():
    assert GenericDbApiAdapter("postgres")._q("orders") == '"orders"'
    assert GenericDbApiAdapter("mysql")._q("orders") == "`orders`"
    assert GenericDbApiAdapter("mysql")._q("a`b") == "`a``b`"
    assert GenericDbApiAdapter("sqlserver")._q("orders") == "[orders]"
    assert GenericDbApiAdapter("sqlserver")._q("a]b") == "[a]]b]"
    assert GenericDbApiAdapter("db2")._q('a"b') == '"a""b"'


def test_limit_per_dialect():
    assert GenericDbApiAdapter("sqlserver")._limit("SELECT a FROM t", 5) == \
        "SELECT TOP 5 a FROM t"
    assert GenericDbApiAdapter("db2")._limit("SELECT a FROM t", 5) == \
        "SELECT a FROM t FETCH FIRST 5 ROWS ONLY"
    assert GenericDbApiAdapter("postgres")._limit("SELECT a FROM t", 5) == \
        "SELECT a FROM t LIMIT 5"


def test_fetch_catalog_postgres_with_pk_fk_and_system_filter():
    routes = [
        ("information_schema.columns", COLUMNS, None),
        ("primary key", [("orders", "order_id"),
                         ("customers", "customer_id")], None),
        ("foreign key", [("orders", "customer_id", "customers",
                          "customer_id")], None),
    ]
    adapter, cursor, conn = _adapter("postgres", routes)
    cat = adapter.fetch_catalog()
    assert {t.name for t in cat.tables} == {"orders", "customers"}
    orders = cat.table("orders")
    assert orders.schema == "public"
    assert orders.column("order_id").is_primary_key
    assert orders.column("order_id").nullable is False
    assert orders.column("status").nullable is True
    assert len(cat.joins) == 1 and cat.joins[0].source == "declared"
    assert conn.closed


def test_fetch_catalog_mysql_fk_uses_referenced_columns():
    # MySQL/TiDB: no constraint_column_usage view; FK targets are
    # referenced_table_name/referenced_column_name on
    # key_column_usage. The ANSI join fails there (1064/1146).
    cols = [("test", "orders", "order_id", "bigint", "NO"),
            ("test", "orders", "customer_id", "bigint", "YES"),
            ("test", "customers", "customer_id", "bigint", "NO"),
            ("otherdb", "orders", "junk_id", "bigint", "YES")]
    routes = [
        ("information_schema.columns", cols, None),
        ("primary key", [("orders", "order_id"),
                         ("customers", "customer_id")], None),
        ("referenced_table_name is not null",
         [("orders", "customer_id", "customers", "customer_id")], None),
    ]
    cursor = FakeCursor(routes)
    adapter = GenericDbApiAdapter(
        "mysql", database="test", connect=lambda: FakeConn(cursor))
    cat = adapter.fetch_catalog()
    assert {t.name for t in cat.tables} == {"orders", "customers"}
    assert cat.table("orders").column("junk_id") is None  # other db filtered
    assert len(cat.joins) == 1
    join = cat.joins[0]
    assert (join.left_table, join.left_column,
            join.right_table, join.right_column) == (
                "orders", "customer_id", "customers", "customer_id")
    fk_sql = [q for q in cursor.queries
              if "referenced_table_name" in q.lower()]
    assert fk_sql and "constraint_column_usage" not in fk_sql[0].lower()
    assert "table_schema = 'test'" in fk_sql[0]


def test_fetch_catalog_ocient_timekey_clustering():
    routes = [
        ("information_schema.columns", COLUMNS, None),
        ("primary key", [("orders", "order_id")], None),
        ("foreign key", [], None),
        ("sys.timekeys", [("orders", "order_ts")], None),
        ("sys.clustering_keys", [("orders", "customer_id")], None),
    ]
    adapter, _, _ = _adapter("ocient", routes)
    cat = adapter.fetch_catalog()
    assert cat.table("orders").time_key == "order_ts"
    assert cat.table("orders").clustering_key == ["customer_id"]


def test_fetch_catalog_db2_syscat_and_indexes():
    cols = [("MYSCHEMA", "ORDERS", "ORDER_ID", "INTEGER", "N"),
            ("MYSCHEMA", "ORDERS", "STATUS", "VARCHAR", "Y")]
    routes = [("syscat.columns", cols, None),
              ("syscat.keycoluse k join syscat.tabconst", [("ORDERS", "ORDER_ID")], None),
              ("syscat.references", [], None),
              ("syscat.indexes", [("ORDERS", "IDX1", "+STATUS")], None)]
    # PK route fragment must not shadow FK route: order matters in fake,
    # references query also mentions keycoluse; put references first.
    routes = [routes[0],
              ("syscat.references", [], None),
              ("type = 'p'", [("ORDERS", "ORDER_ID")], None),
              routes[3]]
    adapter, _, _ = _adapter("db2", routes)
    cat = adapter.fetch_catalog()
    orders = cat.table("ORDERS")
    assert orders is not None and orders.column("ORDER_ID").is_primary_key
    assert orders.indexes and orders.indexes[0]["name"] == "IDX1"


def test_fetch_catalog_survives_pk_fk_failures():
    class BoomCursor(FakeCursor):
        def execute(self, sql):
            if "information_schema.columns" in sql:
                return super().execute(sql)
            raise RuntimeError("catalog view missing")
    cursor = BoomCursor([("information_schema.columns", COLUMNS, None)])
    adapter = GenericDbApiAdapter("postgres", connect=lambda: FakeConn(cursor))
    cat = adapter.fetch_catalog()  # best-effort extras must not break metadata
    assert {t.name for t in cat.tables} == {"orders", "customers"}
    assert cat.joins == []


def test_execute_readonly_postgres_sets_timeout():
    routes = [("statement_timeout", [], None),
              ("select status", [("completed", 3), ("pending", 1)],
               [("status",), ("n",)])]
    adapter, cursor, conn = _adapter("postgres", routes)
    cols, rows = adapter.execute_readonly("SELECT status, n FROM t", 10, 30)
    assert cols == ["status", "n"] and rows[0] == ("completed", 3)
    assert any("statement_timeout = 30000" in q for q in cursor.queries)
    assert conn.closed
    # mysql: no statement_timeout statement
    adapter, cursor, _ = _adapter("mysql", routes[1:])
    adapter.execute_readonly("SELECT status, n FROM t", 10, 30)
    assert not any("statement_timeout" in q for q in cursor.queries)


def test_profile_table_shape_and_sampling():
    routes = [("count(*) from", [(10000,)], None),
              ("information_schema.columns", [("status",), ("amount",)], None),
              ("count(distinct", [(4, 0, "a", "z")], None),
              ("select distinct", [("completed",), ("pending",)], None),
              ("is not null", [("completed",)], None)]
    adapter, cursor, _ = _adapter("postgres", routes)
    profile = adapter.profile_table("orders", sample_rows=100)
    assert profile["row_count"] == 10000 and profile["sampled"] is True
    assert profile["sample_size"] == 100
    assert profile["columns"]["status"]["distinct_count"] == 4
    assert any("oa_sample" in q for q in cursor.queries)  # bounded sample


def test_mysql_profile_partition_sample_aliases_derived_tables():
    # MySQL/TiDB error 1248: every derived table needs its own alias,
    # including inner newest/oldest branches of stratified sample.
    routes = [("count(*) from", [(2964624,)], None),
              ("count(distinct", [(4, 0, "a", "z")], None),
              ("select distinct", [("completed",)], None),
              ("is not null", [("completed",)], None)]
    adapter, cursor, _ = _adapter("mysql", routes)
    profile = adapter.profile_table(
        "nyc_yellow_taxi", sample_rows=100000,
        columns=["payment_type"], partition_column="pickup_ts")
    assert profile["sampled"] is True
    sampled = [q for q in cursor.queries if "oa_sample" in q]
    assert sampled
    for q in sampled:
        assert ") oa_newest UNION ALL" in q
        assert ") oa_oldest) oa_sample" in q
        assert ") UNION ALL" not in q


def test_explain_and_missing_dsn_error():
    adapter, _, _ = _adapter("postgres", [("explain", [("Seq Scan rows=42",)], None)])
    assert "rows=42" in adapter.explain("SELECT 1")
    with env(OA_DB_DSN=None):
        with raises(RuntimeError, "OA_DB_DSN"):
            GenericDbApiAdapter("ocient").execute_readonly("SELECT 1", 1, 1)


def test_fetch_query_history_sources():
    routes = [("sys.completed_queries_persistent", [("SELECT 2",)], [("sql",)]),
              ("sys.completed_queries", [("SELECT 1",)], [("sql",)])]
    adapter, _, _ = _adapter("ocient", routes)
    rows = adapter.fetch_query_history(limit=10)
    assert {r["sql"] for r in rows} == {"SELECT 1", "SELECT 2"}
    assert adapter.fetch_query_history(source="none") == []
    pg, _, _ = _adapter("postgres", [("pg_stat_statements",
                                     [("SELECT 3", 9)], [("sql",), ("calls",)])])
    rows = pg.fetch_query_history()
    assert rows and rows[0]["sql"] == "SELECT 3" and rows[0]["calls"] == 9
    my, _, _ = _adapter("mysql", [])
    assert my.fetch_query_history() == []  # no history source


def test_parse_mysql_dsn_tidb_tls():
    dsn = ("mysql://prefix.root:p%40ss@gateway01.example.com:4000/test"
           "?ssl=true")
    kw = parse_mysql_dsn(dsn, "pymysql")
    assert kw["host"] == "gateway01.example.com" and kw["port"] == 4000
    assert kw["user"] == "prefix.root" and kw["password"] == "p@ss"
    assert kw["database"] == "test" and kw["ssl"]["ca"].endswith(".crt")
    kw2 = parse_mysql_dsn(dsn, "mysql.connector")
    assert kw2["ssl_ca"].endswith(".crt") and kw2["ssl_disabled"] is False
    assert "ssl" not in parse_mysql_dsn(
        "mysql://u:p@h:3306/db", "pymysql")  # no ssl param, no TLS
    assert parse_mysql_dsn("host=h user=u", "pymysql") == {}  # passthrough
    assert parse_mysql_dsn("postgres://u:p@h/db", "pymysql") == {}
    # bounded waits by default, overridable via query params
    assert kw["connect_timeout"] == 10
    assert kw["read_timeout"] == 60 and kw["write_timeout"] == 60
    assert kw2["connection_timeout"] == 10
    kw3 = parse_mysql_dsn(
        "mysql://u:p@h:3306/db?connect_timeout=3&read_timeout=9", "pymysql")
    assert kw3["connect_timeout"] == 3 and kw3["read_timeout"] == 9


def test_parse_postgres_dsn():
    kw = parse_postgres_dsn(
        "postgres://u:p%40ss@db.example.com:5432/app?ssl=true")
    assert kw["host"] == "db.example.com" and kw["port"] == 5432
    assert kw["user"] == "u" and kw["password"] == "p@ss"
    assert kw["dbname"] == "app" and kw["sslmode"] == "require"
    assert kw["connect_timeout"] == 10
    assert parse_postgres_dsn("host=h dbname=d") == {}  # passthrough
    assert parse_postgres_dsn("mysql://u:p@h/db") == {}


if __name__ == "__main__":
    run_tests(globals())
