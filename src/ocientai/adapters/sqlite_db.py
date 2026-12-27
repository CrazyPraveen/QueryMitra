"""SQLite adapter (also the reference implementation of the database port)."""
import sqlite3

from ocientai.domain.catalog import Catalog, Column, Join, Table


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


class SqliteAdapter:
    name = "sqlite"
    dialect = "sqlite"

    def __init__(self, path: str):
        self.path = path

    def _connect(self, readonly: bool = True) -> sqlite3.Connection:
        if readonly and self.path != ":memory:":
            return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True,
                                   check_same_thread=False)
        return sqlite3.connect(self.path, check_same_thread=False)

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

    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int,
                         byte_limit: int | None = None):
        from ocientai.services.result_budget import fetch_bounded
        conn = self._connect()
        try:
            conn.execute("PRAGMA query_only=ON")
            cur = conn.execute(sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            return columns, fetch_bounded(cur, row_limit, byte_limit)
        finally:
            conn.close()

    def stream_readonly(self, sql: str, row_limit: int, timeout_seconds: int,
                        byte_limit: int | None = None):
        from contextlib import contextmanager
        from ocientai.services.result_budget import row_bytes

        @contextmanager
        def _cm():
            conn = self._connect()
            try:
                conn.execute("PRAGMA query_only=ON")
                cur = conn.execute(sql)
                columns = [d[0] for d in cur.description] if cur.description else []

                def gen():
                    sent, total = 0, 0
                    while sent < max(0, int(row_limit)):
                        batch = cur.fetchmany(min(500, row_limit - sent))
                        if not batch:
                            return
                        for row in batch:
                            size = row_bytes(row)
                            if sent and byte_limit and total + size > byte_limit:
                                return
                            total += size
                            sent += 1
                            yield tuple(row)
                yield columns, gen()
            finally:
                conn.close()
        return _cm()

    def explain(self, sql: str) -> str:
        conn = self._connect()
        try:
            rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
            return "\n".join(str(r[-1]) for r in rows)
        finally:
            conn.close()

    def approx_row_count(self, table: str):
        """Cheap count from sqlite_stat1 when ANALYZE has run, else None."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT stat FROM sqlite_stat1 WHERE tbl=? LIMIT 1",
                (table,)).fetchone()
            return int(str(row[0]).split()[0]) if row else None
        except Exception:
            return None
        finally:
            conn.close()

    def table_fingerprint(self, table: str, key_column: str = "") -> dict:
        """Cheap change signal for incremental profiling: count + max key."""
        conn = self._connect()
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM {_q(table)}").fetchone()[0]
            marker = None
            if key_column:
                marker = conn.execute(
                    f"SELECT MAX({_q(key_column)}) FROM {_q(table)}").fetchone()[0]
            return {"row_count": total, "max_key": marker}
        finally:
            conn.close()

    def profile_table(self, table: str, sample_rows: int, columns=None,
                      partition_column: str = "") -> dict:
        """Profile from a bounded sample when the table is bigger than
        sample_rows (never a full scan for stats); distinct counts from a
        sample are scaled estimates labelled distinct_approx."""
        conn = self._connect()
        total = conn.execute(f"SELECT COUNT(*) FROM {_q(table)}").fetchone()[0]
        cols = columns or [r[1] for r in conn.execute(f"PRAGMA table_info({_q(table)})")]
        sampled = bool(sample_rows and total > sample_rows)
        # Stratified sample: half newest partitions (recent stats) + half
        # systematic stride across the whole table. Newest-only sampling
        # skews distinct values when values correlate with time (found by
        # the 1M-row test: status showed 1 of 4 values).
        if sampled:
            half = max(1, int(sample_rows) // 2)
            stride = max(1, total // half)
            while stride > 1 and stride % 2 == 0 or stride % 3 == 0 \
                    or stride % 5 == 0:
                stride += 1  # coprime-ish: avoid aliasing periodic values
            newest = (f"SELECT * FROM {_q(table)}"
                      + (f" ORDER BY {_q(partition_column)} DESC"
                         if partition_column else "")
                      + f" LIMIT {half}")
            try:
                conn.execute(f"SELECT rowid FROM {_q(table)} LIMIT 1")
                spread = (f"SELECT * FROM {_q(table)}"
                          f" WHERE rowid % {stride} = 0 LIMIT {half}")
            except Exception:
                spread = f"SELECT * FROM {_q(table)} LIMIT {half}"
            source = (f"(SELECT * FROM ({newest}) oa_newest UNION ALL "
                      f"SELECT * FROM ({spread}) oa_spread) oa_sample")
        else:
            source = _q(table)
        sample_n = min(total, sample_rows) if sampled else total
        profile = {"row_count": total, "sampled": sampled,
                   "sample_size": sample_n, "columns": {}}
        for col in cols:
            distinct, nulls, mn, mx = conn.execute(
                f"SELECT COUNT(DISTINCT {_q(col)}), SUM(CASE WHEN {_q(col)} IS NULL THEN 1 ELSE 0 END), "
                f"MIN({_q(col)}), MAX({_q(col)}) FROM {source}").fetchone()
            values = [r[0] for r in conn.execute(
                f"SELECT DISTINCT {_q(col)} FROM {source} WHERE {_q(col)} IS NOT NULL LIMIT 500")]
            samples = [r[0] for r in conn.execute(
                f"SELECT {_q(col)} FROM {source} WHERE {_q(col)} IS NOT NULL LIMIT 5")]
            approx = sampled
            est = distinct
            if sampled and distinct is not None and sample_n:
                # scale sample distinct ratio; low-cardinality columns seen in
                # full in the sample stay exact-looking but are still labelled
                est = min(total, round(distinct * total / sample_n)) \
                    if distinct > 100 else distinct
            profile["columns"][col] = {
                "distinct_count": est, "distinct_approx": approx,
                "null_pct": round(100.0 * (nulls or 0) / sample_n, 2) if sample_n else 0.0,
                "min_value": mn, "max_value": mx, "distinct_values": values,
                "sample_values": samples}
        conn.close()
        return profile
