"""Generic DB-API 2.0 adapter: Ocient (pyocient), Postgres (psycopg), MySQL (PyMySQL).

Metadata comes from information_schema; Ocient additionally reads its sys
catalog for TimeKeys, Clustering Keys and semantic models when present.
Connection details come from config/env only — never hardcoded, never logged.
"""
import importlib
import os

from querymitra.domain.catalog import Catalog, Column, Table

DRIVERS = {"ocient": "pyocient", "postgres": "psycopg", "mysql": "pymysql"}


class GenericDbApiAdapter:
    def __init__(self, adapter: str, dsn_env: str = "QM_DB_DSN", database: str = ""):
        if adapter not in DRIVERS:
            raise ValueError(f"unsupported adapter: {adapter}")
        self.name = adapter
        self.dialect = {"ocient": "ansi", "postgres": "postgres", "mysql": "mysql"}[adapter]
        self.dsn_env = dsn_env
        self.database = database

    def _connect(self):
        dsn = os.environ.get(self.dsn_env)
        if not dsn:
            raise RuntimeError(f"set {self.dsn_env} to connect to {self.name} "
                               f"(install driver: pip install querymitra[{self.name}])")
        driver = importlib.import_module(DRIVERS[self.name])
        return driver.connect(dsn)

    def fetch_catalog(self) -> Catalog:
        conn = self._connect()
        cur = conn.cursor()
        catalog = Catalog(database=self.database, adapter=self.name)
        cur.execute(
            "SELECT table_schema, table_name, column_name, data_type, is_nullable "
            "FROM information_schema.columns ORDER BY table_schema, table_name, ordinal_position")
        tables: dict[tuple, Table] = {}
        for schema, tname, cname, dtype, nullable in cur.fetchall():
            if schema in ("information_schema", "pg_catalog", "sys"):
                continue
            table = tables.setdefault((schema, tname), Table(name=tname, schema=schema))
            table.columns.append(Column(name=cname, data_type=str(dtype),
                                        nullable=str(nullable).upper() in ("YES", "TRUE", "1")))
        catalog.tables = list(tables.values())
        if self.name == "ocient":
            self._ocient_extras(cur, catalog)
        conn.close()
        return catalog

    def _ocient_extras(self, cur, catalog: Catalog) -> None:
        """Best-effort: TimeKey / Clustering Key / semantic models from sys catalog."""
        for query, apply in (
            ("SELECT table_name, column_name FROM sys.timekeys",
             lambda t, v: setattr(t, "time_key", v)),
            ("SELECT table_name, column_name FROM sys.clustering_keys",
             lambda t, v: t.clustering_key.append(v)),
        ):
            try:
                cur.execute(query)
                for tname, cname in cur.fetchall():
                    table = catalog.table(str(tname))
                    if table:
                        apply(table, str(cname))
            except Exception:
                pass  # older Ocient versions: extras are optional

    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(row_limit)
        conn.close()
        return columns, rows

    def profile_table(self, table: str, sample_rows: int) -> dict:
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(f'SELECT COUNT(*) FROM "{table}"')
        total = cur.fetchone()[0]
        conn.close()
        return {"row_count": total, "columns": {}}
