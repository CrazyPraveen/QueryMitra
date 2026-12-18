"""API-key auth (401) + deterministic rate limiting (429) over live HTTP."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from test_api_http import _Server


def test_auth_required_except_health():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, api_key="test-secret-key")
        with _Server(app) as srv:
            # health stays public
            status, _ = srv.get("/api/health")
            assert status == 200
            # no key / wrong key -> 401
            status, body = srv.get("/api/catalog")
            assert status == 401 and body["error"] == "unauthorized"
            status, _ = srv.get("/api/catalog",
                                headers={"X-API-Key": "wrong"})
            assert status == 401
            status, _ = srv.post("/api/chat", {"question": "hi"})
            assert status == 401
            # correct key via header and via Bearer
            status, catalog = srv.get(
                "/api/catalog", headers={"X-API-Key": "test-secret-key"})
            assert status == 200 and catalog["tables"]
            status, _ = srv.get(
                "/api/catalog",
                headers={"Authorization": "Bearer test-secret-key"})
            assert status == 200
            # audit log records the 401s too
            statuses = [row["status"] for row in app.store.audit()]
            assert 401 in statuses and 200 in statuses


def test_rate_limit_tiny_budget_is_deterministic():
    with tempfile.TemporaryDirectory() as tmp:
        # 2 requests/minute: first two pass, third is 429 (no timing races:
        # refill is 2/60 tokens/sec, far below 1 during this test)
        app = make_app(tmp, run_all=True, rate_limit_per_minute=2)
        with _Server(app) as srv:
            assert srv.get("/api/catalog")[0] == 200
            assert srv.get("/api/catalog")[0] == 200
            status, body = srv.get("/api/catalog")
            assert status == 429 and "rate limit" in body["error"]
            # health is exempt from the limiter
            assert srv.get("/api/health")[0] == 200


def test_open_mode_when_no_key_configured():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, api_key="",
                       rate_limit_per_minute=0)  # 0 disables limiting
        with _Server(app) as srv:
            for _ in range(5):
                assert srv.get("/api/catalog")[0] == 200


if __name__ == "__main__":
    run_tests(globals())
