"""SQLite metadata store: catalog, glossary, few-shot examples, history, feedback."""
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from querymitra.domain.catalog import Catalog, Column, GlossaryTerm, Join, Table

SCHEMA = """
CREATE TABLE IF NOT EXISTS catalog (id INTEGER PRIMARY KEY CHECK (id=1), payload TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS glossary (term TEXT PRIMARY KEY, payload TEXT, version INTEGER, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS examples (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, source TEXT, approved INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, question TEXT, intent TEXT, sql TEXT, answer TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, rating INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, kind TEXT, status TEXT, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, actor TEXT, action TEXT, status INTEGER, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    # --- catalog ---
    def save_catalog(self, catalog: Catalog) -> None:
        self.conn.execute("INSERT OR REPLACE INTO catalog (id, payload) VALUES (1, ?)",
                          (json.dumps(asdict(catalog), default=str),))
        self.conn.commit()

    def load_catalog(self) -> Catalog | None:
        row = self.conn.execute("SELECT payload FROM catalog WHERE id=1").fetchone()
        if not row:
            return None
        raw = json.loads(row[0])
        tables = []
        for t in raw["tables"]:
            cols = [Column(**c) for c in t.pop("columns")]
            tables.append(Table(columns=cols, **t))
        return Catalog(database=raw["database"], adapter=raw["adapter"],
                       tables=tables, joins=[Join(**j) for j in raw["joins"]])

    # --- glossary (human edits win over auto regeneration) ---
    def save_glossary(self, terms: list[GlossaryTerm]) -> None:
        for term in terms:
            existing = self.conn.execute("SELECT payload FROM glossary WHERE term=?",
                                         (term.term.lower(),)).fetchone()
            if existing and json.loads(existing[0]).get("source") == "human" and term.source == "auto":
                continue
            self.conn.execute(
                "INSERT OR REPLACE INTO glossary (term, payload, version) VALUES (?,?,?)",
                (term.term.lower(), json.dumps(asdict(term)), term.version))
        self.conn.commit()

    def load_glossary(self) -> list[GlossaryTerm]:
        rows = self.conn.execute("SELECT payload FROM glossary ORDER BY term").fetchall()
        return [GlossaryTerm(**json.loads(r[0])) for r in rows]

    def upsert_term(self, term: GlossaryTerm) -> GlossaryTerm:
        existing = self.conn.execute("SELECT version FROM glossary WHERE term=?",
                                     (term.term.lower(),)).fetchone()
        term.version = (existing[0] + 1) if existing else 1
        term.source = "human"
        self.conn.execute("INSERT OR REPLACE INTO glossary (term, payload, version) VALUES (?,?,?)",
                          (term.term.lower(), json.dumps(asdict(term)), term.version))
        self.conn.commit()
        return term

    # --- examples / history / feedback / runs ---
    def add_example(self, question: str, sql: str, source: str = "approved") -> None:
        if not self.conn.execute("SELECT 1 FROM examples WHERE question=? AND sql=?",
                                 (question, sql)).fetchone():
            self.conn.execute("INSERT INTO examples (question, sql, source) VALUES (?,?,?)",
                              (question, sql, source))
            self.conn.commit()

    def examples(self) -> list[dict]:
        return [{"question": q, "sql": s} for q, s in
                self.conn.execute("SELECT question, sql FROM examples WHERE approved=1")]

    def add_history(self, question: str, intent: str, sql: str | None, answer: str) -> None:
        self.conn.execute("INSERT INTO history (question, intent, sql, answer) VALUES (?,?,?,?)",
                          (question, intent, sql, answer))
        self.conn.commit()

    def history(self, limit: int = 50) -> list[dict]:
        cols = ["id", "question", "intent", "sql", "answer", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, question, intent, sql, answer, created_at FROM history ORDER BY id DESC LIMIT ?",
            (limit,))]

    def add_feedback(self, question: str, sql: str, rating: int) -> None:
        self.conn.execute("INSERT INTO feedback (question, sql, rating) VALUES (?,?,?)",
                          (question, sql, rating))
        if rating > 0 and sql:
            self.add_example(question, sql, source="feedback")
        self.conn.commit()

    def log_run(self, kind: str, status: str, detail: str = "") -> None:
        self.conn.execute("INSERT INTO runs (kind, status, detail) VALUES (?,?,?)",
                          (kind, status, detail))
        self.conn.commit()

    # --- audit log / preference data ---
    def add_audit(self, actor: str, action: str, status: int, detail: str = "") -> None:
        self.conn.execute("INSERT INTO audit (actor, action, status, detail) VALUES (?,?,?,?)",
                          (actor, action, status, detail[:500]))
        self.conn.commit()

    def audit(self, limit: int = 50) -> list[dict]:
        cols = ["id", "actor", "action", "status", "detail", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, actor, action, status, detail, created_at FROM audit ORDER BY id DESC LIMIT ?",
            (limit,))]

    def feedback_rows(self) -> list[dict]:
        cols = ["question", "sql", "rating"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT question, sql, rating FROM feedback ORDER BY id")]
