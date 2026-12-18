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
CREATE TABLE IF NOT EXISTS metrics (name TEXT PRIMARY KEY, payload TEXT, source TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY, session_id TEXT, question TEXT, sql TEXT, answer TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS active_learning (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, confidence REAL, reason TEXT, status TEXT DEFAULT 'pending', label_sql TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS semantic_cache (key TEXT PRIMARY KEY, question TEXT, payload TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS eval_runs (id INTEGER PRIMARY KEY, model TEXT, accuracy REAL, passed INTEGER, total INTEGER, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS history_candidates (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, structure_key TEXT UNIQUE, tables TEXT, frequency INTEGER, score REAL, status TEXT DEFAULT 'pending', source TEXT DEFAULT 'history', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, actor TEXT, action TEXT, status INTEGER, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(examples)")]
        if "table_name" not in cols:  # migration: per-table few-shot tag
            self.conn.execute("ALTER TABLE examples ADD COLUMN table_name TEXT DEFAULT ''")
            self.conn.commit()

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
    def add_example(self, question: str, sql: str, source: str = "approved",
                    table: str = "") -> None:
        if not self.conn.execute(
                "SELECT 1 FROM examples WHERE question=? AND sql=? AND table_name=?",
                (question, sql, table)).fetchone():
            self.conn.execute(
                "INSERT INTO examples (question, sql, source, table_name) VALUES (?,?,?,?)",
                (question, sql, source, table))
            self.conn.commit()

    def examples(self) -> list[dict]:
        return [{"question": q, "sql": s, "source": src, "table": tbl or ""}
                for q, s, src, tbl in self.conn.execute(
                    "SELECT question, sql, source, table_name FROM examples WHERE approved=1")]

    def examples_by_table(self) -> dict:
        return {tbl: n for tbl, n in self.conn.execute(
            "SELECT table_name, COUNT(*) FROM examples WHERE approved=1 "
            "AND table_name != '' GROUP BY table_name")}

    def delete_seed_examples(self, table: str) -> int:
        cur = self.conn.execute(
            "DELETE FROM examples WHERE source='seed_table' AND table_name=?", (table,))
        self.conn.commit()
        return cur.rowcount

    def delete_glossary_for_table(self, table: str) -> int:
        """Drop auto glossary terms mapped to a table/its columns (human terms win)."""
        removed = 0
        for term, payload in self.conn.execute("SELECT term, payload FROM glossary").fetchall():
            data = json.loads(payload)
            maps = data.get("maps_to", "")
            if data.get("source") != "human" and (
                    maps == table or maps.startswith(table + ".")
                    or maps.endswith("." + table) or f"({table}." in maps):
                self.conn.execute("DELETE FROM glossary WHERE term=?", (term,))
                removed += 1
        self.conn.commit()
        return removed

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


    # --- layer 3: semantic metrics (human definitions win) ---
    def save_metrics(self, metrics: list[dict]) -> None:
        for m in metrics:
            existing = self.conn.execute(
                "SELECT source FROM metrics WHERE name=?", (m["name"],)).fetchone()
            if existing and existing[0] == "human" and m.get("source") == "auto":
                continue
            self.conn.execute(
                "INSERT OR REPLACE INTO metrics (name, payload, source) VALUES (?,?,?)",
                (m["name"], json.dumps(m), m.get("source", "auto")))
        self.conn.commit()

    def load_metrics(self) -> list[dict]:
        return [json.loads(r[0]) for r in
                self.conn.execute("SELECT payload FROM metrics ORDER BY name")]

    def upsert_metric(self, metric: dict) -> dict:
        metric = {**metric, "source": "human"}
        self.save_metrics([metric])
        return metric

    # --- layer 7: conversation memory + preferences ---
    def add_turn(self, session_id: str, question: str, sql, answer: str) -> None:
        if not session_id:
            return
        self.conn.execute(
            "INSERT INTO conversations (session_id, question, sql, answer) VALUES (?,?,?,?)",
            (session_id, question, sql, answer))
        self.conn.commit()

    def conversation(self, session_id: str, limit: int = 10) -> list[dict]:
        cols = ["question", "sql", "answer", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT question, sql, answer, created_at FROM conversations "
            "WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, limit))]

    def set_preference(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO preferences VALUES (?,?)", (key, value))
        self.conn.commit()

    def get_preference(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM preferences WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    # --- layer 8: active learning queue ---
    def queue_active_learning(self, question: str, sql, confidence: float, reason: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO active_learning (question, sql, confidence, reason) VALUES (?,?,?,?)",
            (question, sql, confidence, reason))
        self.conn.commit()
        return cur.lastrowid

    def active_learning_queue(self, status: str = "pending") -> list[dict]:
        cols = ["id", "question", "sql", "confidence", "reason", "status", "label_sql"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, question, sql, confidence, reason, status, label_sql "
            "FROM active_learning WHERE status=? ORDER BY id", (status,))]

    def label_active_learning(self, item_id: int, label_sql: str) -> dict:
        row = self.conn.execute("SELECT question FROM active_learning WHERE id=?",
                                (item_id,)).fetchone()
        if not row:
            raise ValueError(f"no active-learning item {item_id}")
        self.conn.execute(
            "UPDATE active_learning SET status='labelled', label_sql=? WHERE id=?",
            (label_sql, item_id))
        self.conn.commit()
        self.add_example(row[0], label_sql, source="active_learning")
        return {"id": item_id, "question": row[0], "label_sql": label_sql,
                "status": "labelled"}

    # --- layer 10: semantic cache ---
    def cache_get(self, key: str, ttl_seconds: int):
        import time as _time
        row = self.conn.execute(
            "SELECT payload, created_at FROM semantic_cache WHERE key=?", (key,)).fetchone()
        if not row or _time.time() - row[1] > ttl_seconds:
            return None
        return json.loads(row[0])

    def cache_put(self, key: str, question: str, payload: dict) -> None:
        import time as _time
        self.conn.execute(
            "INSERT OR REPLACE INTO semantic_cache VALUES (?,?,?,?)",
            (key, question, json.dumps(payload, default=str), _time.time()))
        self.conn.commit()

    # --- layer 14: eval runs / regression history ---
    def record_eval(self, model: str, report: dict) -> None:
        self.conn.execute(
            "INSERT INTO eval_runs (model, accuracy, passed, total, detail) VALUES (?,?,?,?,?)",
            (model, report.get("execution_accuracy", 0), report.get("passed", 0),
             report.get("total", 0), json.dumps(report.get("results", []), default=str)[:8000]))
        self.conn.commit()

    def eval_history(self, limit: int = 50) -> list[dict]:
        cols = ["id", "model", "accuracy", "passed", "total", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, model, accuracy, passed, total, created_at FROM eval_runs "
            "ORDER BY id DESC LIMIT ?", (limit,))]


    # --- history mining approval queue ---
    def queue_history_candidate(self, question, sql, structure_key, tables,
                                frequency, score) -> int | None:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO history_candidates "
            "(question, sql, structure_key, tables, frequency, score) VALUES (?,?,?,?,?,?)",
            (question, sql, structure_key, json.dumps(tables), frequency, score))
        self.conn.commit()
        return cur.lastrowid if cur.rowcount else None

    def history_candidates(self, status: str = "pending") -> list[dict]:
        cols = ["id", "question", "sql", "tables", "frequency", "score", "status", "source"]
        rows = [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, question, sql, tables, frequency, score, status, source "
            "FROM history_candidates WHERE status=? ORDER BY score DESC, id", (status,))]
        for row in rows:
            row["tables"] = json.loads(row["tables"] or "[]")
        return rows

    def decide_history_candidate(self, candidate_id: int, approve: bool) -> dict:
        row = self.conn.execute(
            "SELECT question, sql, tables, status FROM history_candidates WHERE id=?",
            (candidate_id,)).fetchone()
        if not row:
            raise ValueError(f"no history candidate {candidate_id}")
        question, sql, tables, status = row[0], row[1], json.loads(row[2] or "[]"), row[3]
        new_status = "approved" if approve else "rejected"
        self.conn.execute("UPDATE history_candidates SET status=? WHERE id=?",
                          (new_status, candidate_id))
        self.conn.commit()
        if approve:  # few-shot + training data, tagged source=history per table
            for table in tables or [""]:
                self.add_example(question, sql, source="history", table=table)
        return {"id": candidate_id, "question": question, "sql": sql,
                "tables": tables, "status": new_status}
