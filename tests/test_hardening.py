"""Hardening tests: API-key auth, rate limiting, audit log (live HTTP server)."""
import json
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.api.server import App, make_handler
from querymitra.config import load_config
from querymitra.services.sample import create_sample_db
from querymitra.services.security import RateLimiter, check_api_key

ROOT = Path(__file__).parents[1]


def test_api_key_check():
    assert check_api_key("", None) is True          # open local-dev mode
    assert check_api_key("secret", "secret") is True
    assert check_api_key("secret", "wrong") is False
    assert check_api_key("secret", None) is False


def test_rate_limiter_bucket():
    limiter = RateLimiter(3)
    assert [limiter.allow("a", now=100.0) for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("b", now=100.0) is True    # per-client buckets
    assert limiter.allow("a", now=160.0) is True    # refilled after a minute
    assert RateLimiter(0).allow("a") is True        # 0 disables


def _serve(tmp_path, **overrides):
    db = create_sample_db(str(tmp_path / "sample.db"))
    config = replace(load_config(ROOT / "config" / "app.toml"),
                     store_path=str(tmp_path / "store.db"), **overrides)
    app = App(config, db)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return app, server, f"http://127.0.0.1:{server.server_address[1]}"


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_auth_rate_limit_and_audit(tmp_path=None):
    import tempfile
    tmp_path = Path(tmp_path or tempfile.mkdtemp())
    app, server, base = _serve(tmp_path, api_key="test-key", rate_limit_per_minute=3)
    try:
        assert _get(base + "/api/health")[0] == 200                    # public
        assert _get(base + "/api/catalog")[0] == 401                   # no key
        assert _get(base + "/api/catalog", {"X-API-Key": "bad"})[0] == 401
        ok = {"Authorization": "Bearer test-key"}
        assert _get(base + "/api/catalog", ok)[0] == 200
        assert _get(base + "/api/catalog", ok)[0] == 200
        assert _get(base + "/api/catalog", ok)[0] == 200
        assert _get(base + "/api/catalog", ok)[0] == 429               # budget spent
        actions = [(a["action"], a["status"]) for a in app.store.audit()]
        assert ("GET /api/catalog", 401) in actions
        assert ("GET /api/catalog", 429) in actions
        assert ("GET /api/catalog", 200) in actions
    finally:
        server.shutdown()


if __name__ == "__main__":
    test_api_key_check()
    test_rate_limiter_bucket()
    test_http_auth_rate_limit_and_audit()
    print("hardening tests passed")
