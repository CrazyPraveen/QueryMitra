"""SQLite metadata store: catalog, glossary, few-shot examples, history, feedback.

Performance (v1.4): WAL journal (concurrent readers + one writer),
synchronous=NORMAL, busy_timeout, indexes on hot lookup columns, and
in-memory caches for catalog/glossary/examples/metrics invalidated on
every write. All SQL is parameterised; sqlite3 caches prepared
statements internally, so repeated queries skip re-parsing.
"""
import copy
import functools
import json
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path

from ocientai.domain.catalog import Catalog, Column, GlossaryTerm, Join, Table

SCHEMA = """
CREATE TABLE IF NOT EXISTS catalog (id INTEGER PRIMARY KEY CHECK (id=1), payload TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS glossary (term TEXT PRIMARY KEY, payload TEXT, version INTEGER, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS examples (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, source TEXT, approved INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, question TEXT, intent TEXT, sql TEXT, answer TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, rating INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, kind TEXT, status TEXT, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS metrics (name TEXT PRIMARY KEY, payload TEXT, source TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY, session_id TEXT, question TEXT, sql TEXT, answer TEXT, state TEXT DEFAULT '{}', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS active_learning (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, confidence REAL, reason TEXT, status TEXT DEFAULT 'pending', label_sql TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS semantic_cache (key TEXT PRIMARY KEY, question TEXT, payload TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS eval_runs (id INTEGER PRIMARY KEY, model TEXT, accuracy REAL, passed INTEGER, total INTEGER, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS history_candidates (id INTEGER PRIMARY KEY, question TEXT, sql TEXT, structure_key TEXT UNIQUE, tables TEXT, frequency INTEGER, score REAL, status TEXT DEFAULT 'pending', source TEXT DEFAULT 'history', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY, metric TEXT, current REAL, baseline REAL, change_pct REAL, severity TEXT, message TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS saved_questions (id INTEGER PRIMARY KEY, name TEXT, question TEXT, sql TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, actor TEXT, action TEXT, status INTEGER, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS golden_questions (id INTEGER PRIMARY KEY, question TEXT UNIQUE, gold_sql TEXT, expect TEXT DEFAULT 'rows', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS glossary_versions (id INTEGER PRIMARY KEY, term TEXT, version INTEGER, payload TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS synonym_proposals (id INTEGER PRIMARY KEY, word TEXT, canonical TEXT, status TEXT DEFAULT 'pending', conflicts TEXT DEFAULT '[]', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY, title TEXT, text TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS scheduled_answers (id INTEGER PRIMARY KEY, name TEXT, question TEXT, cron TEXT, channel TEXT DEFAULT 'webhook', destination TEXT DEFAULT '', enabled INTEGER DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS accuracy_runs (id INTEGER PRIMARY KEY, tenant_id TEXT, accuracy REAL, confident_wrong_rate REAL, clarify_rate REAL, passed INTEGER, total INTEGER, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_history_scope_outcome ON history(scope, outcome);
CREATE INDEX IF NOT EXISTS idx_history_question ON history(lower(question));
CREATE INDEX IF NOT EXISTS idx_examples_approved ON examples(approved, table_name);
CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations(session_id, id);
CREATE INDEX IF NOT EXISTS idx_feedback_question ON feedback(lower(question));
CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit(created_at);
"""


def _locked(fn):
    """Serialise store writes and cache fills on the store RLock.

    Without this, concurrent handler threads race the in-memory caches:
    a reader can fetch the old/empty value, a writer saves + invalidates,
    then the reader caches its stale value (unprofiled catalog, or
    examples=[]) indefinitely. Multi-statement writes (catalog + version
    + cache clear) also interleave, and the shared :memory: connection
    commits other threads' partial work. RLock: nested calls are fine."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrapper


class Store:
    def __init__(self, path: str, tenant_id: str = "default"):
        # Tenant isolation: non-default tenants get their own store file,
        # so catalog/glossary/metrics/examples/cache/log/golden never mix.
        self.tenant_id = (tenant_id or "default").strip().lower()
        if path != ":memory:" and self.tenant_id != "default":
            pp = Path(path)
            path = str(pp.with_name(
                f"{pp.stem}.{self.tenant_id}{pp.suffix or '.db'}"))
        self.path = path
        self._lock = threading.RLock()
        self._cache: dict = {}
        self._local = threading.local()
        self._conns: dict[int, sqlite3.Connection] = {}
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._main_conn = self._connect()
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA cache_size=-8000")  # ~8MB page cache
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.executescript(SCHEMA)
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(examples)")]
        if "table_name" not in cols:  # migration: per-table few-shot tag
            self.conn.execute("ALTER TABLE examples ADD COLUMN table_name TEXT DEFAULT ''")
        ecols = [r[1] for r in self.conn.execute("PRAGMA table_info(examples)")]
        if "created_at" not in ecols:
            self.conn.execute("ALTER TABLE examples ADD COLUMN created_at TEXT DEFAULT CURRENT_TIMESTAMP")
        # migration: enriched question log (scope/outcome/latency/feedback)
        hcols = [r[1] for r in self.conn.execute("PRAGMA table_info(history)")]
        for col, ddl in (("scope", "TEXT DEFAULT ''"), ("outcome", "TEXT DEFAULT ''"),
                         ("latency_ms", "INTEGER"), ("feedback", "INTEGER"),
                         ("session_id", "TEXT DEFAULT ''"),
                         ("catalog_version", "INTEGER DEFAULT 0")):
            if col not in hcols:
                self.conn.execute(f"ALTER TABLE history ADD COLUMN {col} {ddl}")
        ccols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(conversations)")]
        if "state" not in ccols:  # migration: structured turn state
            self.conn.execute(
                "ALTER TABLE conversations ADD COLUMN state TEXT DEFAULT '{}'")
        self.conn.execute("CREATE TABLE IF NOT EXISTS meta "
                          "(key TEXT PRIMARY KEY, value TEXT)")
        # indexes after migrations so upgraded stores get them too
        self.conn.executescript(INDEXES)
        self.conn.commit()

    def _connect(self):
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @property
    def conn(self):
        """Thread-local connection (file stores): concurrent users never
        share one sqlite3 connection/cursor state. :memory: stays shared."""
        if self.path == ":memory:":
            return self._main_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
            with self._lock:
                alive = {t.ident for t in threading.enumerate()}
                for ident, stale in list(self._conns.items()):
                    if ident not in alive:
                        try:
                            stale.close()
                        except Exception:
                            pass
                        del self._conns[ident]
                self._conns[threading.get_ident()] = conn
        return conn

    @conn.setter
    def conn(self, value) -> None:
        self._main_conn = value

    def close(self) -> None:
        """Release every SQLite connection + in-RAM caches (tenant
        view eviction). Safe to call twice."""
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
            if self._main_conn not in conns:
                conns.append(self._main_conn)
            self._cache.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def _invalidate(self, *keys: str) -> None:
        for key in keys or tuple(self._cache):
            self._cache.pop(key, None)

    # --- catalog ---
    @_locked
    def catalog_version(self) -> int:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key='catalog_version'").fetchone()
        return int(row[0]) if row else 0

    @_locked
    def save_catalog(self, catalog: Catalog) -> None:
        self.conn.execute("INSERT OR REPLACE INTO catalog (id, payload) VALUES (1, ?)",
                          (json.dumps(asdict(catalog), default=str),))
        # every refresh/drift save bumps the version -> semantic cache keys
        # change, so stale answers are never served after a refresh
        self.conn.execute(
            "INSERT OR REPLACE INTO meta VALUES ('catalog_version', ?)",
            (str(self.catalog_version() + 1),))
        self.conn.execute("DELETE FROM semantic_cache")
        self.conn.commit()
        self._cache["catalog"] = copy.deepcopy(catalog)

    def load_catalog(self) -> Catalog | None:
        with self._lock:
            cached = self._cache.get("catalog")
        if cached is not None:
            # Safe outside the lock: save_catalog replaces the cache entry
            # with a fresh object, it never mutates the cached one, and
            # callers only ever receive deep copies.
            return copy.deepcopy(cached)
        with self._lock:
            cached = self._cache.get("catalog")  # filled while we copied
            if cached is not None:
                return copy.deepcopy(cached)
            row = self.conn.execute(
                "SELECT payload FROM catalog WHERE id=1").fetchone()
            if not row:
                return None
            raw = json.loads(row[0])
            tables = []
            for t in raw["tables"]:
                cols = [Column(**c) for c in t.pop("columns")]
                tables.append(Table(columns=cols, **t))
            catalog = Catalog(database=raw["database"],
                              adapter=raw["adapter"], tables=tables,
                              joins=[Join(**j) for j in raw["joins"]])
            self._cache["catalog"] = copy.deepcopy(catalog)
            return catalog

    # --- glossary (human edits win over auto regeneration) ---
    @_locked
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
        self._invalidate("glossary")

    @_locked
    def load_glossary(self) -> list[GlossaryTerm]:
        if "glossary" not in self._cache:
            rows = self.conn.execute(
                "SELECT payload FROM glossary ORDER BY term").fetchall()
            self._cache["glossary"] = [GlossaryTerm(**json.loads(r[0]))
                                       for r in rows]
        return copy.deepcopy(self._cache["glossary"])

    @_locked
    def upsert_term(self, term: GlossaryTerm) -> GlossaryTerm:
        existing = self.conn.execute("SELECT version FROM glossary WHERE term=?",
                                     (term.term.lower(),)).fetchone()
        term.version = (existing[0] + 1) if existing else 1
        term.source = "human"
        self.conn.execute("INSERT OR REPLACE INTO glossary (term, payload, version) VALUES (?,?,?)",
                          (term.term.lower(), json.dumps(asdict(term)), term.version))
        self.conn.execute(
            "INSERT INTO glossary_versions (term, version, payload) VALUES (?,?,?)",
            (term.term.lower(), term.version, json.dumps(asdict(term))))
        self.conn.commit()
        self._invalidate("glossary")
        return term

    def glossary_versions(self, term: str = "") -> list[dict]:
        rows = self.conn.execute(
            "SELECT term, version, payload, created_at FROM glossary_versions "
            + ("WHERE term=? " if term else "") + "ORDER BY id DESC LIMIT 200",
            (term.lower(),) if term else ()).fetchall()
        return [{"term": t, "version": v, "payload": json.loads(p), "created_at": c}
                for t, v, p, c in rows]

    @_locked
    def propose_synonym(self, word: str, canonical: str) -> dict:
        from ocientai.services.improvements import synonym_proposal
        proposal = synonym_proposal(word, canonical, self.load_glossary())
        cur = self.conn.execute(
            "INSERT INTO synonym_proposals (word, canonical, conflicts) VALUES (?,?,?)",
            (proposal["word"], proposal["canonical"], json.dumps(proposal["conflicts"])))
        self.conn.commit()
        return {"id": cur.lastrowid, **proposal}

    def synonym_proposals(self, status: str = "pending") -> list[dict]:
        return [{"id": i, "word": w, "canonical": c, "status": st,
                 "conflicts": json.loads(conf or "[]"), "created_at": created}
                for i, w, c, st, conf, created in self.conn.execute(
                    "SELECT id, word, canonical, status, conflicts, created_at "
                    "FROM synonym_proposals WHERE status=? ORDER BY id", (status,))]

    @_locked
    def decide_synonym_proposal(self, proposal_id: int, approve: bool) -> dict:
        row = self.conn.execute(
            "SELECT word, canonical FROM synonym_proposals WHERE id=?",
            (proposal_id,)).fetchone()
        if not row:
            raise ValueError("synonym proposal not found")
        status = "approved" if approve else "rejected"
        self.conn.execute("UPDATE synonym_proposals SET status=? WHERE id=?",
                          (status, proposal_id)); self.conn.commit()
        learned = self.learn_synonym(row[0], row[1]) if approve else None
        return {"id": proposal_id, "status": status, "learned": learned}

    @_locked
    def add_document(self, title: str, text: str) -> dict:
        cur = self.conn.execute("INSERT INTO documents (title, text) VALUES (?,?)",
                                (str(title)[:300], str(text)[:200000]))
        self.conn.commit(); return {"id": cur.lastrowid, "title": title}

    def documents(self) -> list[dict]:
        return [{"id": i, "title": t, "text": x} for i, t, x in
                self.conn.execute("SELECT id, title, text FROM documents ORDER BY id")]

    @_locked
    def schedule_answer(self, name, question, cron, channel="webhook", destination="") -> dict:
        from ocientai.services.automation import cron_matches
        from datetime import datetime
        cron_matches(cron, datetime.now())
        if channel not in ("webhook", "email", "slack"):
            raise ValueError("channel must be webhook, email or slack")
        cur = self.conn.execute(
            "INSERT INTO scheduled_answers (name, question, cron, channel, destination) VALUES (?,?,?,?,?)",
            (str(name)[:200], str(question)[:2000], cron, channel, str(destination)[:500]))
        self.conn.commit()
        return {"id": cur.lastrowid, "name": name, "question": question, "cron": cron,
                "channel": channel, "destination": destination, "enabled": True}

    def scheduled_answers(self) -> list[dict]:
        return [{"id": i, "name": n, "question": q, "cron": c, "channel": ch,
                 "destination": d, "enabled": bool(e)}
                for i, n, q, c, ch, d, e in self.conn.execute(
                    "SELECT id,name,question,cron,channel,destination,enabled FROM scheduled_answers ORDER BY id")]

    def scheduler_history(self, limit: int = 50) -> list[dict]:
        return [{"kind": k, "status": st, "detail": d, "created_at": c}
                for k, st, d, c in self.conn.execute(
                    "SELECT kind,status,detail,created_at FROM runs WHERE kind LIKE 'schedule:%' ORDER BY id DESC LIMIT ?",
                    (limit,))]

    # --- examples / history / feedback / runs ---
    @_locked
    def add_example(self, question: str, sql: str, source: str = "approved",
                    table: str = "") -> None:
        if not self.conn.execute(
                "SELECT 1 FROM examples WHERE question=? AND sql=? AND table_name=?",
                (question, sql, table)).fetchone():
            self.conn.execute(
                "INSERT INTO examples (question, sql, source, table_name) VALUES (?,?,?,?)",
                (question, sql, source, table))
            self.conn.commit()
            self._invalidate("examples")

    @_locked
    def examples(self) -> list[dict]:
        if "examples" not in self._cache:
            self._cache["examples"] = [
                {"question": q, "sql": s, "source": src, "table": tbl or "",
                 "created_at": created}
                for q, s, src, tbl, created in self.conn.execute(
                    "SELECT question, sql, source, table_name, created_at FROM examples "
                    "WHERE approved=1")]
        return copy.deepcopy(self._cache["examples"])

    def examples_count(self) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM examples WHERE approved=1").fetchone()[0])

    def glossary_count(self) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM glossary").fetchone()[0])

    @_locked
    def examples_by_table(self) -> dict:
        return {tbl: n for tbl, n in self.conn.execute(
            "SELECT table_name, COUNT(*) FROM examples WHERE approved=1 "
            "AND table_name != '' GROUP BY table_name")}

    @_locked
    def delete_seed_examples(self, table: str) -> int:
        cur = self.conn.execute(
            "DELETE FROM examples WHERE source='seed_table' AND table_name=?", (table,))
        self.conn.commit()
        self._invalidate("examples")
        return cur.rowcount

    @_locked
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
        self._invalidate("glossary")
        return removed

    @_locked
    def add_history(self, question: str, intent: str, sql: str | None, answer: str,
                    scope: str = "", outcome: str = "", latency_ms: int | None = None,
                    session_id: str = "", catalog_version: int = 0) -> int:
        cur = self.conn.execute(
            "INSERT INTO history (question, intent, sql, answer, scope, outcome, "
            "latency_ms, session_id, catalog_version) VALUES (?,?,?,?,?,?,?,?,?)",
            (question, intent, sql, answer, scope, outcome, latency_ms,
             session_id, catalog_version))
        self.conn.commit()
        return cur.lastrowid

    def history(self, limit: int = 50) -> list[dict]:
        cols = ["id", "question", "intent", "sql", "answer", "scope", "outcome",
                "latency_ms", "feedback", "session_id", "catalog_version", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            f"SELECT {', '.join(cols)} FROM history ORDER BY id DESC LIMIT ?",
            (limit,))]

    def similar_questions(self, question: str, limit: int = 3) -> list[dict]:
        """Past successful in-scope questions similar to this one (few-shot reuse)."""
        rows = [dict(zip(["question", "sql", "intent"], r)) for r in self.conn.execute(
            "SELECT question, sql, intent FROM history WHERE scope='in_scope' "
            "AND outcome='answered' AND sql IS NOT NULL AND sql != '' "
            "ORDER BY id DESC LIMIT 500")]
        if not rows or limit <= 0:
            return []
        from ocientai.services.retrieval import BM25
        scores = BM25([r["question"] for r in rows]).scores(question)
        ranked = sorted(zip(scores, rows), key=lambda p: -p[0])
        seen, out = set(), []
        for score, row in ranked:
            key = row["question"].lower()
            if score <= 0 or key in seen or key == question.lower():
                continue
            seen.add(key)
            out.append({**row, "score": round(score, 3)})
            if len(out) >= limit:
                break
        return out

    def question_analytics(self) -> dict:
        """Unanswered / out-of-scope / repeated-question analytics."""
        def counts(sql):
            return {k or "unknown": n for k, n in self.conn.execute(sql)}
        return {
            "total": self.conn.execute("SELECT COUNT(*) FROM history").fetchone()[0],
            "by_scope": counts("SELECT scope, COUNT(*) FROM history GROUP BY scope"),
            "by_outcome": counts("SELECT outcome, COUNT(*) FROM history GROUP BY outcome"),
            "by_intent": counts("SELECT intent, COUNT(*) FROM history GROUP BY intent"),
            "avg_latency_ms": self.conn.execute(
                "SELECT AVG(latency_ms) FROM history WHERE latency_ms IS NOT NULL"
            ).fetchone()[0],
            "top_repeated": [{"question": q, "count": n} for q, n in self.conn.execute(
                "SELECT question, COUNT(*) n FROM history GROUP BY lower(question) "
                "ORDER BY n DESC LIMIT 10")],
            "recent_unanswered": [dict(zip(["question", "scope", "outcome", "created_at"], r))
                                  for r in self.conn.execute(
                "SELECT question, scope, outcome, created_at FROM history "
                "WHERE outcome IN ('out_of_scope','ambiguous','error','clarify') "
                "ORDER BY id DESC LIMIT 20")],
        }

    @_locked
    def add_feedback(self, question: str, sql: str, rating: int) -> None:
        self.conn.execute("INSERT INTO feedback (question, sql, rating) VALUES (?,?,?)",
                          (question, sql, rating))
        self.conn.execute(
            "UPDATE history SET feedback=? WHERE id=(SELECT MAX(id) FROM history "
            "WHERE lower(question)=lower(?))", (rating, question))
        if rating > 0 and sql:
            self.add_example(question, sql, source="feedback")
        self.conn.commit()

    @_locked
    def log_run(self, kind: str, status: str, detail: str = "") -> None:
        self.conn.execute("INSERT INTO runs (kind, status, detail) VALUES (?,?,?)",
                          (kind, status, detail))
        self.conn.commit()

    # --- audit log / preference data ---
    @_locked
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
    @_locked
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
        self._invalidate("metrics")

    @_locked
    def load_metrics(self) -> list[dict]:
        if "metrics" not in self._cache:
            self._cache["metrics"] = [json.loads(r[0]) for r in self.conn.execute(
                "SELECT payload FROM metrics ORDER BY name")]
        return copy.deepcopy(self._cache["metrics"])

    def upsert_metric(self, metric: dict) -> dict:
        metric = {**metric, "source": "human"}
        self.save_metrics([metric])
        return metric

    # --- layer 7: conversation memory + preferences ---
    @_locked
    def add_turn(self, session_id: str, question: str, sql,
                 answer: str, state=None) -> None:
        if not session_id:
            return
        try:
            payload = json.dumps(state or {}, default=str)[:20000]
        except (TypeError, ValueError):
            payload = "{}"
        self.conn.execute(
            "INSERT INTO conversations (session_id, question, sql, "
            "answer, state) VALUES (?,?,?,?,?)",
            (session_id, question, sql, answer, payload))
        # keep the last 50 turns per session (memory is 10; the rest
        # is audit headroom, not unbounded growth)
        self.conn.execute(
            "DELETE FROM conversations WHERE session_id=? AND id NOT IN "
            "(SELECT id FROM conversations WHERE session_id=? "
            "ORDER BY id DESC LIMIT 50)", (session_id, session_id))
        self.conn.commit()

    def conversation(self, session_id: str, limit: int = 10) -> list[dict]:
        cols = ["question", "sql", "answer", "state", "created_at"]
        turns = []
        for r in self.conn.execute(
                "SELECT question, sql, answer, state, created_at "
                "FROM conversations WHERE session_id=? "
                "ORDER BY id DESC LIMIT ?", (session_id, limit)):
            turn = dict(zip(cols, r))
            try:
                turn["state"] = json.loads(turn.get("state") or "{}")
            except (TypeError, ValueError):
                turn["state"] = {}
            turns.append(turn)
        return turns

    @_locked
    def set_preference(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO preferences VALUES (?,?)", (key, value))
        self.conn.commit()

    @_locked
    def get_preference(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM preferences WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    # --- layer 8: active learning queue ---
    @_locked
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

    @_locked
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
    @_locked
    def cache_get(self, key: str, ttl_seconds: int):
        import time as _time
        row = self.conn.execute(
            "SELECT payload, created_at FROM semantic_cache WHERE key=?", (key,)).fetchone()
        if not row or _time.time() - row[1] > ttl_seconds:
            return None
        return json.loads(row[0])

    @_locked
    def cache_put(self, key: str, question: str, payload: dict) -> None:
        """Byte/entry/row-capped semantic cache (config [performance]).

        Cached payloads keep at most semantic_cache_max_rows rows;
        oversized payloads are skipped; oldest entries are pruned so
        total stored payload bytes stay under the byte budget."""
        import time as _time
        from ocientai.services.tuning import tune
        max_rows = max(0, int(tune(
            "performance", "semantic_cache_max_rows", 200)))
        max_bytes = max(1024, int(tune(
            "performance", "semantic_cache_max_bytes", 8 * 1024 * 1024)))
        max_entries = max(1, int(tune(
            "performance", "semantic_cache_max_entries", 256)))
        trimmed = dict(payload)
        if isinstance(trimmed.get("rows"), list) \
                and len(trimmed["rows"]) > max_rows:
            trimmed["rows"] = trimmed["rows"][:max_rows]
            trimmed["rows_truncated"] = True
        blob = json.dumps(trimmed, default=str)
        if len(blob.encode("utf-8", "replace")) > max_bytes:
            return
        self.conn.execute(
            "INSERT OR REPLACE INTO semantic_cache VALUES (?,?,?,?)",
            (key, question, blob, _time.time()))
        # prune oldest beyond entry cap, then beyond byte budget
        self.conn.execute(
            "DELETE FROM semantic_cache WHERE key IN ("
            "SELECT key FROM semantic_cache ORDER BY created_at DESC "
            "LIMIT -1 OFFSET ?)", (max_entries,))
        while True:
            total = self.conn.execute(
                "SELECT COALESCE(SUM(LENGTH(payload)),0) "
                "FROM semantic_cache").fetchone()[0]
            count = self.conn.execute(
                "SELECT COUNT(*) FROM semantic_cache").fetchone()[0]
            if total <= max_bytes or count <= 1:
                break
            self.conn.execute(
                "DELETE FROM semantic_cache WHERE key = ("
                "SELECT key FROM semantic_cache "
                "ORDER BY created_at ASC LIMIT 1)")
        self.conn.commit()

    # --- layer 14: eval runs / regression history ---
    @_locked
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
    @_locked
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

    @_locked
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


    # --- proactive anomaly alerts (FUTURE.md) ---
    @_locked
    def add_alert(self, alert: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO alerts (metric, current, baseline, change_pct, severity, message)"
            " VALUES (?,?,?,?,?,?)",
            (alert.get("metric"), alert.get("current"), alert.get("baseline"),
             alert.get("change_pct"), alert.get("severity"), alert.get("message")))
        self.conn.commit()
        return cur.lastrowid

    def alerts(self, limit: int = 50) -> list[dict]:
        cols = ["id", "metric", "current", "baseline", "change_pct",
                "severity", "message", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, metric, current, baseline, change_pct, severity, message,"
            " created_at FROM alerts ORDER BY id DESC LIMIT ?", (limit,))]


    # --- saved questions (AUDIT.md product) ---
    @_locked
    def save_question(self, name: str, question: str, sql: str = "") -> dict:
        cur = self.conn.execute(
            "INSERT INTO saved_questions (name, question, sql) VALUES (?,?,?)",
            (name, question, sql))
        self.conn.commit()
        return {"id": cur.lastrowid, "name": name, "question": question, "sql": sql}

    def saved_questions(self) -> list[dict]:
        cols = ["id", "name", "question", "sql", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, name, question, sql, created_at FROM saved_questions"
            " ORDER BY id DESC")]


    # --- backup / restore / prewarm (v1.4 automations) ---
    # --- golden questions + accuracy (per tenant: own store file) ---
    @_locked
    def add_golden(self, question: str, gold_sql: str | None = None,
                   expect: str = "rows") -> dict:
        self.conn.execute(
            "INSERT OR REPLACE INTO golden_questions (question, gold_sql, expect)"
            " VALUES (?,?,?)", (question, gold_sql, expect))
        self.conn.commit()
        return {"question": question, "gold_sql": gold_sql, "expect": expect}

    def golden_questions(self) -> list[dict]:
        cols = ["id", "question", "gold_sql", "expect"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, question, gold_sql, expect FROM golden_questions ORDER BY id")]

    @_locked
    def record_accuracy(self, report: dict) -> None:
        self.conn.execute(
            "INSERT INTO accuracy_runs (tenant_id, accuracy,"
            " confident_wrong_rate, clarify_rate, passed, total, detail)"
            " VALUES (?,?,?,?,?,?,?)",
            (self.tenant_id, report.get("accuracy", 0),
             report.get("confident_wrong_rate", 0),
             report.get("clarify_rate", 0), report.get("passed", 0),
             report.get("total", 0),
             json.dumps(report, default=str)[:20000]))
        self.conn.commit()

    def accuracy_history(self, limit: int = 20) -> list[dict]:
        cols = ["id", "tenant_id", "accuracy", "confident_wrong_rate",
                "clarify_rate", "passed", "total", "created_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(
            "SELECT id, tenant_id, accuracy, confident_wrong_rate,"
            " clarify_rate, passed, total, created_at FROM accuracy_runs"
            " ORDER BY id DESC LIMIT ?", (limit,))]

    @_locked
    def learn_synonym(self, word: str, canonical: str) -> dict:
        """Learn a customer's own wording: add `word` as a synonym of the
        glossary term / table / column named `canonical` (tenant-local)."""
        word = word.strip().lower()
        canonical = canonical.strip()
        if not word or not canonical or word == canonical.lower():
            return {"learned": False, "reason": "empty or identical"}
        terms = self.load_glossary()
        target = next((t for t in terms
                       if t.term.lower() == canonical.lower()
                       or t.maps_to.lower() == canonical.lower()), None)
        if target is None:
            target = GlossaryTerm(term=canonical, definition="",
                                  synonyms=[], maps_to=canonical)
        if word not in [s.lower() for s in target.synonyms]:
            target.synonyms = [*target.synonyms, word]
        self.upsert_term(target)
        return {"learned": True, "word": word, "canonical": target.term,
                "synonyms": target.synonyms, "tenant_id": self.tenant_id}

    def backup(self, dest: str) -> dict:
        """Consistent online backup via the SQLite backup API."""
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(dest)
        try:
            with self._lock:
                self.conn.backup(target)
        finally:
            target.close()
        return {"backup": dest, "bytes": Path(dest).stat().st_size}

    def restore(self, source: str) -> dict:
        """Replace store contents from a backup file; caches invalidated."""
        if not Path(source).exists():
            raise ValueError(f"backup not found: {source}")
        incoming = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        try:
            with self._lock:
                incoming.backup(self.conn)
        finally:
            incoming.close()
        self._invalidate()
        return {"restored_from": source,
                "catalog_version": self.catalog_version()}

    @_locked
    def prewarm(self) -> dict:
        """Load hot data into the in-memory caches at startup."""
        catalog = self.load_catalog()
        return {"tables": len(catalog.tables) if catalog else 0,
                "glossary_terms": len(self.load_glossary()),
                "examples": len(self.examples()),
                "metrics": len(self.load_metrics())}
