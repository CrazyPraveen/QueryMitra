"""SQLite adapter (also the reference implementation of the database port)."""
import sqlite3

from querymitra.domain.catalog import Catalog, Column, Join, Table


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


class SqliteAdapter:
    name = "sqlite"
    dialect = "sqlite"

    def __init__(self, path: str):
        self.path = path

    def _connect(self, readonly: bool = True) -> sqlite3.Connection:
        if readonly and self.path != ":memory:":
            return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        return sqlite3.connect(self.path)

    def fetch_catalog(self) -> Catalog:
        conn = self._connect()
        catalog = Catalog(database=self.path, adapter=self.name)
        objects = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
            "AND type IN ('table','view') ORDER BY name").fetchall()
        for kind, name in objects:
            table = Table(name=name, kind=kind)
            for cid, col, ctype, notnull, _dflt, pk in conn.execute(f"PRAGMA table_info({_q(name)})"):
                table.columns.append(Column(name=col, data_type=ctype or "",
                                            nullable=not bool(notnull),
                                            is_primary_key=bool(pk)))
            for row in conn.execute(f"PRAGMA foreign_key_list({_q(name)})"):
                # id, seq, ref_table, from_col, to_col, ...
                catalog.joins.append(Join(name, row[3], row[2], row[4] or "id", source="declared"))
            for idx in conn.execute(f"PRAGMA index_list({_q(name)})"):
                cols = [r[2] for r in conn.execute(f"PRAGMA index_info({_q(idx[1])})")]
                table.indexes.append({"name": idx[1], "columns": cols, "unique": bool(idx[2])})
            catalog.tables.append(table)
        conn.close()
        return catalog

    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int):
        conn = self._connect()
        conn.execute(f"PRAGMA query_only=ON")
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(row_limit)
        conn.close()
        return columns, rows

    def profile_table(self, table: str, sample_rows: int, columns=None) -> dict:
        conn = self._connect()
        total = conn.execute(f"SELECT COUNT(*) FROM {_q(table)}").fetchone()[0]
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({_q(table)})")]
        profile = {"row_count": total, "columns": {}}
        for col in cols:
            distinct, nulls, mn, mx = conn.execute(
                f"SELECT COUNT(DISTINCT {_q(col)}), SUM(CASE WHEN {_q(col)} IS NULL THEN 1 ELSE 0 END), "
                f"MIN({_q(col)}), MAX({_q(col)}) FROM {_q(table)}").fetchone()
            values = [r[0] for r in conn.execute(
                f"SELECT DISTINCT {_q(col)} FROM {_q(table)} WHERE {_q(col)} IS NOT NULL LIMIT 500")]
            samples = [r[0] for r in conn.execute(
                f"SELECT {_q(col)} FROM {_q(table)} WHERE {_q(col)} IS NOT NULL LIMIT 5")]
            profile["columns"][col] = {
                "distinct_count": distinct, "null_pct": round(100.0 * (nulls or 0) / total, 2) if total else 0.0,
                "min_value": mn, "max_value": mx, "distinct_values": values, "sample_values": samples}
        conn.close()
        return profile
