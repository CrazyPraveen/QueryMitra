"""Row + byte budgets for query results (general, any DB/schema).

A row cap alone does not bound memory: 1,000 rows of wide TEXT/BLOB
cells can be hundreds of MB. Every execution path collects rows
through here so the materialised result stays under a config byte
budget; streaming paths check the same budget as they yield.
"""
from __future__ import annotations

import sys

DEFAULT_RESULT_BYTE_LIMIT = 8 * 1024 * 1024
DEFAULT_EXPORT_BYTE_LIMIT = 32 * 1024 * 1024


def cell_bytes(value) -> int:
    if value is None:
        return 8
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value) + 33
    if isinstance(value, str):
        return len(value.encode("utf-8", "replace")) + 49
    return sys.getsizeof(value)


def row_bytes(row) -> int:
    try:
        values = row.values() if isinstance(row, dict) else row
        return 56 + sum(cell_bytes(v) for v in values)
    except TypeError:
        return cell_bytes(row)


def default_byte_limit() -> int:
    try:
        from ocientai.services.tuning import tune
        return max(1024, int(tune(
            "performance", "result_byte_limit", DEFAULT_RESULT_BYTE_LIMIT)))
    except Exception:
        return DEFAULT_RESULT_BYTE_LIMIT


def collect_rows(rows, row_limit: int, byte_limit: int | None = None):
    """Materialise at most row_limit rows and byte_limit bytes.

    Stops before the row that would cross the byte budget (a single
    oversized first row is still returned, truncated by callers'
    cell caps, so a legit one-row answer never becomes empty).
    Returns (rows, truncated_by_bytes)."""
    cap = default_byte_limit() if byte_limit is None else int(byte_limit)
    out, total, truncated = [], 0, False
    for row in rows:
        if len(out) >= max(0, int(row_limit)):
            truncated = True
            break
        size = row_bytes(row)
        if out and cap > 0 and total + size > cap:
            truncated = True
            break
        out.append(row if isinstance(row, (tuple, dict)) else tuple(row))
        total += size
    return out, truncated


def fetch_bounded(cursor, row_limit: int, byte_limit: int | None = None,
                  chunk_rows: int = 500):
    """fetchmany loop under row+byte budgets (never fetchall)."""
    def gen():
        remaining = max(0, int(row_limit))
        while remaining > 0:
            batch = cursor.fetchmany(min(chunk_rows, remaining))
            if not batch:
                return
            yield from batch
            remaining -= len(batch)
    rows, _truncated = collect_rows(gen(), row_limit, byte_limit)
    return rows


def execute_bounded(adapter, sql, row_limit, timeout_seconds, byte_limit=None):
    """adapter.execute_readonly with byte budget when it supports it
    (older/fake adapters with the 3-arg contract still work)."""
    import inspect
    fn = adapter.execute_readonly
    try:
        params = inspect.signature(fn).parameters
        supports = "byte_limit" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        supports = False
    if supports:
        return fn(sql, row_limit, timeout_seconds, byte_limit=byte_limit)
    rows_cols = fn(sql, row_limit, timeout_seconds)
    columns, rows = rows_cols
    bounded, _ = collect_rows(rows, row_limit, byte_limit)
    return columns, bounded
