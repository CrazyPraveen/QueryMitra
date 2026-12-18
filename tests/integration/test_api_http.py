"""Live HTTP API on an ephemeral port (stdlib server, mock LLM)."""
import json, sys, tempfile, threading, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.api.server import make_handler


class _Server:
    def __init__(self, app):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                ctype = resp.headers.get("Content-Type", "")
                return resp.status, (json.loads(raw) if "json" in ctype
                                     else raw.decode(errors="replace"))
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                return exc.code, json.loads(raw)
            except ValueError:
                return exc.code, raw.decode(errors="replace")

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.request("POST", path, body if body is not None else {}, **kw)


def test_api_full_surface():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        with _Server(app) as srv:
            status, health = srv.get("/api/health")
            assert status == 200 and health["status"] == "ok"
            assert health["adapter"] == "sqlite"
            assert health["llm_provider"] == "mock"

            status, summary = srv.post("/api/run/all")
            assert status == 200 and summary["tables"] == 5

            status, chat = srv.post("/api/chat", {
                "question": "how many customers are there?"})
            assert status == 200 and chat["rows"] == [[200]]

            status, catalog = srv.get("/api/catalog")
            assert status == 200
            assert {t["name"] for t in catalog["tables"]} >= {"orders",
                                                              "customers"}
            status, glossary = srv.get("/api/glossary")
            assert status == 200 and len(glossary) > 10
            status, metrics = srv.get("/api/metrics")
            assert status == 200 and any(m["name"] == "revenue"
                                         for m in metrics)

            # granular refresh: table / column / values
            status, refreshed = srv.post("/api/refresh/table/orders")
            assert status == 200 and refreshed["row_count"] == 2000
            status, refreshed = srv.post("/api/refresh/column/orders/status")
            assert status == 200 and refreshed["distinct_count"] == 4
            status, refreshed = srv.post("/api/refresh/values/customers/city")
            assert status == 200 and "Chennai" in refreshed["values"]["city"]

            # history mining + approval queue (sqlite adapter: no history
            # source, so mine returns cleanly; queue seeded via store)
            status, mined = srv.post("/api/history/mine")
            assert status == 200 and mined["enabled"] is True
            cid = app.store.queue_history_candidate(
                "how many orders?", "SELECT COUNT(*) FROM orders WHERE status = ?",
                "itest-key", ["orders"], 2, 2.5)
            status, candidates = srv.get("/api/history/candidates")
            assert status == 200 and candidates[0]["id"] == cid
            status, decided = srv.post(f"/api/history/candidates/{cid}/approve")
            assert status == 200 and decided["status"] == "approved"
            assert any(e["source"] == "history" for e in app.store.examples())

            # feedback teaches
            status, fb = srv.post("/api/feedback", {
                "question": "how many customers are there?",
                "sql": "SELECT COUNT(*) FROM customers", "rating": 1})
            assert status == 200 and fb["status"] == "ok"

            # saved questions round-trip
            status, saved = srv.post("/api/saved-questions", {
                "name": "daily orders", "question": "how many orders?",
                "sql": "SELECT COUNT(*) FROM orders"})
            assert status == 200 and saved["name"] == "daily orders"
            status, listed = srv.get("/api/saved-questions")
            assert status == 200 and listed[0]["name"] == "daily orders"

            # digest / analytics / conflicts / osi / canary / alerts
            status, digest = srv.get("/api/digest")
            assert status == 200 and "digest" in digest["digest_markdown"]
            status, analytics = srv.get("/api/question-analytics")
            assert status == 200 and analytics["total"] >= 1
            status, conflicts = srv.get("/api/glossary/conflicts")
            assert status == 200 and isinstance(conflicts, list)
            status, osi = srv.get("/api/osi")
            assert status == 200 and "semantic_model:" in osi
            status, imported = srv.post("/api/osi/import", {"yaml": osi})
            assert status == 200 and imported["datasets"]
            status, canary = srv.get("/api/canary?session=abc")
            assert status == 200 and "canary" in canary
            status, alerts = srv.get("/api/alerts")
            assert status == 200 and isinstance(alerts, list)
            status, anomaly = srv.post("/api/anomaly-check",
                                       {"update_baseline": True})
            assert status == 200 and anomaly["enabled"] is True
            assert anomaly["current"].get("customer_count") == 200.0

            # glossary upsert (PUT) + history + audit + eval report
            status, term = srv.request("PUT", "/api/glossary", {
                "term": "revenue", "definition": "human def",
                "maps_to": "SUM(orders.total_amount)", "synonyms": ["sales"]})
            assert status == 200 and term["source"] == "human"
            status, history = srv.get("/api/history")
            assert status == 200 and history
            status, audit_rows = srv.get("/api/audit")
            assert status == 200 and audit_rows  # requests were audited
            status, report = srv.get("/api/eval-report")
            assert status == 200 and "models" in report
            status, queue = srv.get("/api/active-learning")
            assert status == 200 and isinstance(queue, list)

            # drift check + voice disabled + 404s
            status, drift = srv.post("/api/drift")
            assert status == 200 and drift["drift"]["changed"] is False
            status, voice = srv.post("/api/voice", {"text": "hi"})
            assert status == 400 and "voice disabled" in voice["error"]
            status, missing = srv.get("/api/nope")
            assert status == 404
            status, missing = srv.post("/api/nope")
            assert status == 404
            # frontend served at /
            status, html = srv.get("/")
            assert status == 200 and "<html" in html.lower()


if __name__ == "__main__":
    run_tests(globals())
