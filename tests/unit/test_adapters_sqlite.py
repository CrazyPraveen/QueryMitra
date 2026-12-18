import sys, sqlite3, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import raises, run_tests
from ocientai.adapters.sqlite_db import SqliteAdapter, _q
from ocientai.services.sample import create_sample_db


def _db(tmp):
    path = str(Path(tmp) / "t.db")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE authors (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE books (id INTEGER PRIMARY KEY,
            author_id INTEGER REFERENCES authors(id), title TEXT, price REAL);
        CREATE VIEW book_titles AS SELECT title FROM books;
        CREATE INDEX idx_books_author ON books(author_id);
        INSERT INTO authors VALUES (1,'Asha'),(2,'Bala'),(3,NULL);
    """.replace("INSERT INTO authors VALUES (1,'Asha'),(2,'Bala'),(3,NULL);",
                "INSERT INTO authors VALUES (1,'Asha'),(2,'Bala');"))
    conn.executemany("INSERT INTO books VALUES (?,?,?,?)",
                     [(i, 1 + i % 2, f"Book {i}", float(i * 10)) for i in range(1, 21)])
    conn.commit(); conn.close()
    return path


def test_quote_identifier_escapes_quotes():
    assert _q("orders") == '"orders"'
    assert _q('we"ird') == '"we""ird"'


def test_fetch_catalog_tables_views_keys_joins_indexes():
    with tempfile.TemporaryDirectory() as tmp:
        cat = SqliteAdapter(_db(tmp)).fetch_catalog()
    assert cat.adapter == "sqlite"
    names = {t.name: t for t in cat.tables}
    assert set(names) == {"authors", "books", "book_titles"}
    assert names["book_titles"].kind == "view"
    assert names["authors"].column("id").is_primary_key
    assert names["authors"].column("name").nullable is False
    assert any(j.left_table == "books" and j.right_table == "authors"
               and j.source == "declared" for j in cat.joins)
    assert any(idx["columns"] == ["author_id"] for idx in names["books"].indexes)


def test_execute_readonly_columns_rows_and_limit():
    with tempfile.TemporaryDirectory() as tmp:
        adapter = SqliteAdapter(_db(tmp))
        cols, rows = adapter.execute_readonly(
            "SELECT title, price FROM books ORDER BY price", 5, 30)
        assert cols == ["title", "price"] and len(rows) == 5
        assert rows[0][1] == 10.0
        # read-only connection: writes must fail
        with raises(sqlite3.Error):
            adapter.execute_readonly("DELETE FROM books", 5, 30)
        cols, rows = adapter.execute_readonly("SELECT COUNT(*) AS n FROM books", 5, 30)
        assert rows == [(20,)]


def test_explain_returns_plan_text():
    with tempfile.TemporaryDirectory() as tmp:
        plan = SqliteAdapter(_db(tmp)).explain("SELECT * FROM books WHERE id = 1")
    assert isinstance(plan, str) and plan


def test_profile_table_full_and_sampled():
    with tempfile.TemporaryDirectory() as tmp:
        adapter = SqliteAdapter(_db(tmp))
        profile = adapter.profile_table("books", sample_rows=100000)
        assert profile["row_count"] == 20 and profile["sampled"] is False
        price = profile["columns"]["price"]
        assert price["distinct_count"] == 20 and price["min_value"] == 10.0
        assert price["max_value"] == 200.0 and price["null_pct"] == 0.0
        assert profile["columns"]["author_id"]["distinct_count"] == 2
        # sampled profile is labelled approximate, bounded sample size
        sampled = adapter.profile_table("books", sample_rows=5)
        assert sampled["sampled"] is True and sampled["sample_size"] == 5
        assert sampled["row_count"] == 20
        assert sampled["columns"]["price"]["distinct_approx"] is True
        # column subset profiling
        subset = adapter.profile_table("books", 1000, columns=["title"])
        assert list(subset["columns"]) == ["title"]


def test_profile_sample_db_shape():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        adapter = SqliteAdapter(db)
        cat = adapter.fetch_catalog()
        assert len(cat.tables) == 5
        profile = adapter.profile_table("orders", 100000)
        assert profile["row_count"] == 2000
        assert set(profile["columns"]["status"]["distinct_values"]) == {
            "completed", "pending", "cancelled", "refunded"}


if __name__ == "__main__":
    run_tests(globals())
