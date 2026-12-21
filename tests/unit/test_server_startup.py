"""Server/startup stability: readiness honesty, auto pipeline, HTTP/1.1
keep-alive framing, complete JSON errors, store thread-safety.

Regression cover for the live 100-question review: 50 truncated
responses, HTTP 500s, catalog unprofiled + few_shots=0 after deploy,
ready false-positive, intermittent 'No schema available'."""
import http.client
import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, make_config, run_tests  # noqa: E402
from ocientai.api.server import StartupNotReady, make_server  # noqa: E402
from ocientai.services import pipeline  # noqa: E402
from ocientai.services.store import Store  # noqa: E402


def _serve(app):
    server = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def test_readiness_not_ready_until_profiled_with_examples():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)  # nothing run: post-deploy state
        ready = app.readiness()
        assert ready["ready"] is False and ready["degraded"] is True
        assert "catalog_missing" in ready["reasons"]
        assert ready["checks"]["examples"] is False

        app.run("metadata")  # catalog present but unprofiled, 0 examples
        ready = app.readiness()
        assert ready["ready"] is False, ready
        assert ready["checks"]["catalog"] is True
        assert ready["checks"]["profiled"] is False
        assert "catalog_unprofiled" in ready["reasons"]
        assert "examples_missing" in ready["reasons"]
        assert ready["few_shots"] == 0

        app.run("all")
        ready = app.readiness()
        assert ready["ready"] is True and ready["degraded"] is False, ready
        assert ready["examples"] > 0 and ready["glossary_terms"] > 0
        assert ready["unprofiled_tables"] == []


def test_ensure_startup_builds_missing_stages_then_noops():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("metadata")  # unprofiled + no glossary/examples
        state = app.ensure_startup(background=False)
        assert state["status"] == "ready", state
        assert app.readiness()["ready"] is True
        assert app.store.examples_count() > 0
        # second call: already ready, no pipeline steps
        report = pipeline.ensure_catalog_ready(
            app.adapter, app.store, app.config)
        assert report["steps"] == [] and report["after"]["ready"] is True


def test_ensure_startup_from_empty_store():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        state = app.ensure_startup(background=False)
        assert state["status"] == "ready", state
        assert set(state["steps"]) == {"metadata", "profiling", "glossary"}
        out = app.chat("how many customers are there?")
        assert out["rows"] == [[200]], out


def test_chat_waits_for_startup_then_503s_bounded():
    with tempfile.TemporaryDirectory() as tmp:
        config = make_config(tmp)
        object.__setattr__(config, "performance",
                           {**config.performance,
                            "startup_wait_seconds": 0.2,
                            "auto_startup_pipeline": False})
        from _oa_helpers import make_app as _mk
        app = _mk(tmp, performance=config.performance)
        # simulate a startup repair in progress
        app._set_startup_state(status="running")
        app._startup_done.clear()
        try:
            app.chat("how many customers are there?")
            raise AssertionError("expected StartupNotReady")
        except StartupNotReady as exc:
            assert exc.status == 503
        finally:
            app._set_startup_state(status="ready")
            app._startup_done.set()


def test_http_keepalive_framing_and_complete_json_errors():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        server, port = _serve(app)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            def request(method, path, body=None, raw=None):
                data = raw if raw is not None else (
                    json.dumps(body).encode() if body is not None else None)
                conn.request(method, path, body=data,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                payload = resp.read()  # raises IncompleteRead if truncated
                assert resp.version == 11, resp.version  # HTTP/1.1
                length = resp.getheader("Content-Length")
                if length is not None:
                    assert int(length) == len(payload)
                return resp.status, payload

            # body-bearing route that ignores its body must not poison
            # the next request on the same connection
            status, _ = request("POST", "/api/run/metadata", {})
            assert status == 200
            status, payload = request(
                "POST", "/api/chat",
                {"question": "how many customers are there?"})
            assert status == 200
            assert json.loads(payload)["rows"] == [[200]]
            # malformed JSON / missing question -> complete 400 JSON
            status, payload = request("POST", "/api/chat", raw=b"{nope")
            assert status == 400 and json.loads(payload)["code"]
            status, payload = request("POST", "/api/chat", {})
            assert status == 400 and "question" in payload.decode()
            # unknown route -> 404 JSON, connection still usable
            status, payload = request("GET", "/api/nope")
            assert status == 404 and json.loads(payload)["error"]
            status, payload = request("GET", "/api/ready")
            assert status == 200 and json.loads(payload)["ready"] is True
            status, payload = request("GET", "/api/health")
            assert status == 200 and json.loads(payload)["status"] == "ok"
            # chunked SSE + export terminate cleanly on same connection
            status, payload = request(
                "POST", "/api/chat/stream",
                {"question": "how many customers are there?"})
            assert status == 200 and b"event: done" in payload
            status, payload = request(
                "POST", "/api/export",
                {"sql": "SELECT city FROM customers", "format": "csv"})
            assert status == 200 and payload.startswith(b"city")
            status, _ = request("GET", "/api/health")
            assert status == 200
        finally:
            conn.close()
            server.shutdown()
            server.server_close()


def test_http_500_is_complete_json_and_connection_survives():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)

        def boom(*args, **kwargs):
            raise RuntimeError("kaboom")

        app.engine.ask = boom
        server, port = _serve(app)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            conn.request("POST", "/api/chat",
                         body=json.dumps({"question": "hi"}).encode(),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read())
            assert resp.status == 500 and payload["error"] == "kaboom"
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            assert resp.status == 200
            assert json.loads(resp.read())["status"] == "ok"
        finally:
            conn.close()
            server.shutdown()
            server.server_close()


def test_ready_endpoint_503_when_degraded():
    with tempfile.TemporaryDirectory() as tmp:
        config = make_config(tmp)
        app = make_app(tmp, performance={**config.performance,
                                         "auto_startup_pipeline": False})
        server, port = _serve(app)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            conn.request("GET", "/api/ready")
            resp = conn.getresponse()
            payload = json.loads(resp.read())
            assert resp.status == 503, payload
            assert payload["ready"] is False and payload["degraded"] is True
            conn.close()
        finally:
            server.shutdown()
            server.server_close()


def test_chat_payload_trimmed_but_export_full():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        app.engine.ask = lambda *a, **k: {
            "intent": "table", "sql": "SELECT 1", "answer": "ok",
            "columns": ["x"], "rows": [["y" * 5000]] * 500,
            "chart": None, "warnings": ["w"] * 50, "cost": {}}
        out = app.chat("list things")
        assert len(out["rows"]) == 200 and out["total_rows"] == 500
        assert out["rows_truncated"] is True
        assert len(out["rows"][0][0]) <= 2001
        assert len(out["warnings"]) == 20
        full = app.chat("list things", trim_payload=False)
        assert len(full["rows"]) == 500


def test_chart_sanity_single_row_percentage_no_pie():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        app.engine.ask = lambda *a, **k: {
            "intent": "compare", "sql": "SELECT 1", "answer": "ok",
            "columns": ["percentage", "average_with", "average_without"],
            "rows": [[25.0, 23.0, 25.0]],
            "chart": {"chart_type": "pie", "x": "percentage",
                      "y": "average_with", "title": "nonsense"},
            "cost": {}}
        assert app.chat("percentage with average vs without")["chart"] \
            is None
        # grouped share pie (categorical x, several rows) survives
        app.engine.ask = lambda *a, **k: {
            "intent": "chart", "sql": "SELECT 1", "answer": "ok",
            "columns": ["segment", "share_pct"],
            "rows": [["retail", 60.0], ["wholesale", 40.0]],
            "chart": {"chart_type": "pie", "x": "segment",
                      "y": "share_pct", "title": "share"},
            "cost": {}}
        assert app.chat("share by segment pie")["chart"]["x"] == "segment"


def test_slow_chat_chunked_heartbeat_and_idle_release():
    import socket
    import time
    import urllib.request
    with tempfile.TemporaryDirectory() as tmp:
        config = make_config(tmp)
        app = make_app(tmp, run_all=True, performance={
            **config.performance,
            "http_heartbeat_after_seconds": 0.05,
            "http_keep_alive_idle_seconds": 0.5})

        def slow_ask(*args, **kwargs):
            time.sleep(0.35)
            return {"intent": "answer", "sql": "SELECT 1",
                    "answer": "slow ok", "columns": ["total"],
                    "rows": [[1]], "chart": None, "cost": {}}

        app.engine.ask = slow_ask
        server, port = _serve(app)
        try:
            # slow chat: chunked heartbeat whitespace, then complete
            # JSON (urllib must not see IncompleteRead)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {"question": "how many customers?"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                assert resp.headers.get("Transfer-Encoding") == "chunked"
                payload = resp.read()
            assert payload.startswith(b" ")
            assert json.loads(payload)["answer"] == "slow ok"

            # slow failure after heartbeats: complete error JSON body
            def slow_boom(*args, **kwargs):
                time.sleep(0.35)
                raise RuntimeError("slow kaboom")

            app.engine.ask = slow_boom
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {"question": "how many customers?"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read())
            assert payload["error"] == "slow kaboom"
            assert payload["status"] == 500 and payload["code"]

            # idle keep-alive connection is released promptly, so
            # pooled proxy connections cannot hold handler threads
            sock = socket.create_connection(("127.0.0.1", port),
                                            timeout=15)
            try:
                sock.sendall(b"GET /api/health HTTP/1.1\r\n"
                             b"Host: localhost\r\n\r\n")
                data = b""
                while b"\r\n\r\n" not in data or \
                        len(data.split(b"\r\n\r\n", 1)[1]) < 2:
                    chunk = sock.recv(4096)
                    assert chunk, data
                    data += chunk
                    head, _, body = data.partition(b"\r\n\r\n")
                    length = int(next(
                        line.split(b":", 1)[1] for line in
                        head.split(b"\r\n")
                        if line.lower().startswith(b"content-length")))
                    if len(body) >= length:
                        break
                assert b"keep-alive" in data.lower()
                sock.settimeout(5)
                assert sock.recv(4096) == b""  # server closed idle conn
            finally:
                sock.close()
        finally:
            server.shutdown()
            server.server_close()


def test_store_concurrent_writes_and_cache_freshness():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        store = app.store
        errors = []

        def worker(n):
            try:
                for i in range(25):
                    store.add_example(f"q{n}-{i}?", "SELECT 1",
                                      source="test", table="customers")
                    store.add_history(f"q{n}-{i}?", "answer", "SELECT 1",
                                      "ok")
                    assert store.load_catalog() is not None
                    store.examples()
                    store.load_glossary()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,))
                   for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        # cache must reflect every committed write (no stale examples=[])
        questions = {e["question"] for e in store.examples()}
        assert all(f"q{n}-{i}?" in questions
                   for n in range(8) for i in range(25))
        assert store.examples_count() == len(store.examples())


def test_store_memory_concurrent_writes():
    store = Store(":memory:")
    errors = []

    def worker(n):
        try:
            for i in range(25):
                store.add_history(f"q{n}-{i}", "answer", None, "ok")
                store.add_example(f"q{n}-{i}?", "SELECT 1", source="test")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert len(store.history(limit=500)) == 200
    assert store.examples_count() == 200


def test_profiling_one_bad_table_does_not_sink_the_rest():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        app.run("metadata")
        original = app.adapter.profile_table

        def flaky(name, *args, **kwargs):
            if name == "products":
                raise RuntimeError("table gone")
            return original(name, *args, **kwargs)

        app.adapter.profile_table = flaky
        try:
            catalog = pipeline.run_profiling(
                app.adapter, app.store, app.config)
        finally:
            app.adapter.profile_table = original
        assert catalog.profile_stats["errors"] == {"products": "table gone"}
        assert catalog.table("customers").row_count == 200
        status = pipeline.store_catalog_status(app.store, app.config)
        assert status["unprofiled_tables"] == ["products"]


if __name__ == "__main__":
    run_tests(globals())
