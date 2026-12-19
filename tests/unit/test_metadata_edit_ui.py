"""Metadata/profiling view + glossary/metric editing:
API edit roundtrip (human edits survive auto regeneration, validated)
and frontend wiring in all 3 UI copies."""
import json, pathlib, sys, tempfile, threading, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests  # noqa: E402
from ocientai.api.server import make_handler  # noqa: E402
from ocientai.domain.catalog import GlossaryTerm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
COPIES = ["src/ocientai/static/index.html", "index.html", "docs/index.html"]


def _request(port, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_glossary_metric_edit_roundtrip_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("all")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            # catalog carries profiling detail for the UI table view
            status, catalog = _request(port, "GET", "/api/catalog")
            assert status == 200 and catalog["tables"] and catalog["joins"]
            cols = [c for t in catalog["tables"] for c in t["columns"]]
            assert any(c["distinct_values"] for c in cols)
            assert any(c["null_pct"] is not None for c in cols)
            assert any(c["is_primary_key"] for c in cols)
            # add + edit a glossary term
            status, saved = _request(port, "PUT", "/api/glossary", {
                "term": "gmv", "definition": "Gross merchandise value",
                "synonyms": ["gross sales", "turnover"],
                "maps_to": "orders.total_amount"})
            assert status == 200 and saved["source"] == "human"
            status, terms = _request(port, "GET", "/api/glossary")
            gmv = next(t for t in terms if t["term"] == "gmv")
            assert gmv["synonyms"] == ["gross sales", "turnover"]
            # human edit survives auto regeneration
            app.store.save_glossary([GlossaryTerm(
                term="gmv", definition="auto overwrite attempt", source="auto")])
            assert next(t for t in app.glossary()
                        if t["term"] == "gmv")["definition"] == \
                "Gross merchandise value"
            # add + edit a metric
            status, saved = _request(port, "PUT", "/api/metrics", {
                "name": "gmv_total", "expression": "SUM(orders.total_amount)",
                "definition": "GMV across all orders"})
            assert status == 200 and saved["source"] == "human"
            status, metrics = _request(port, "GET", "/api/metrics")
            assert any(m["name"] == "gmv_total" for m in metrics)
            app.store.save_metrics([{"name": "gmv_total",
                                     "expression": "COUNT(*)",
                                     "source": "auto"}])
            assert next(m for m in app.store.load_metrics()
                        if m["name"] == "gmv_total")["expression"] == \
                "SUM(orders.total_amount)"
            # validation: empty term / bad kind / DDL expression -> 400
            for path, body in [
                    ("/api/glossary", {"term": "  "}),
                    ("/api/glossary", {"term": "x", "kind": "bogus"}),
                    ("/api/metrics", {"name": "9bad", "expression": "SUM(x)"}),
                    ("/api/metrics", {"name": "ok",
                                      "expression": "SUM(x); DROP TABLE t"}),
                    ("/api/metrics", {"name": "ok", "expression": ""})]:
                status, payload = _request(port, "PUT", path, body)
                assert status == 400 and payload["error"], (path, body, payload)
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_frontend_metadata_edit_wiring_all_copies():
    for rel in COPIES:
        html = (ROOT / rel).read_text()
        for marker in ["function renderTables", "colDetail", "distinct_values",
                       "null_pct", "min ", "PII: ", "FK →", "Indexes:",
                       "data-edit-term", "data-add-term", "data-edit-metric",
                       "data-add-metric", "showTermForm", "showMetricForm",
                       "putJson('/api/glossary'", "putJson('/api/metrics'",
                       "human edits survive"]:
            assert marker in html, (rel, marker)


if __name__ == "__main__":
    run_tests(globals())
