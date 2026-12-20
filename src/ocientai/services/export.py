"""Result pagination + streaming CSV/JSON export for large results.

Generators yield chunks so a 100k-row export never materialises as one
string in memory; the HTTP layer writes/flushes chunk by chunk.
"""
import csv
import io
import json

from ocientai.services.tuning import tune


def paginate(rows: list, page: int = 1, page_size: int | None = None) -> dict:
    page = max(1, int(page))
    if page_size is None:
        page_size = tune("export", "default_page_size", 100)
    page_size = max(1, min(int(page_size), tune("export", "max_page_size", 10000)))
    total = len(rows)
    start = (page - 1) * page_size
    return {"rows": rows[start:start + page_size], "page": page,
            "page_size": page_size, "total_rows": total,
            "total_pages": max(1, -(-total // page_size)),
            "has_next": start + page_size < total}


def iter_csv(columns: list, rows, chunk_rows: int | None = None):
    if chunk_rows is None:
        chunk_rows = tune("export", "chunk_rows", 500)
    """Yield CSV text chunks (header first)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    pending = 0
    for row in rows:
        writer.writerow(["" if v is None else v for v in row])
        pending += 1
        if pending >= chunk_rows:
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate(0)
            pending = 0
    tail = buffer.getvalue()
    if tail:
        yield tail


def iter_json_lines(columns: list, rows):
    """Yield JSON-lines (one object per row) — streamable, jq-friendly."""
    for row in rows:
        yield json.dumps(dict(zip(columns, row)), default=str) + "\n"


def iter_json_array(columns: list, rows):
    yield "["
    first = True
    for row in rows:
        yield ("" if first else ",") + json.dumps(
            dict(zip(columns, row)), default=str)
        first = False
    yield "]"


EXPORTERS = {"csv": (iter_csv, "text/csv"),
             "jsonl": (iter_json_lines, "application/x-ndjson"),
             "json": (iter_json_array, "application/json")}
