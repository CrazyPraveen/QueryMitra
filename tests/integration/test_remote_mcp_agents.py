"""Remote MCP (POST /mcp) + agent layer over live HTTP, mock LLM."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from test_api_http import _Server

KEY = {"X-API-Key": "test-secret-key"}


def _rpc(srv, method, params=None, headers=None, rid=1):
    return srv.post("/mcp", {"jsonrpc": "2.0", "id": rid, "method": method,
                             "params": params or {}}, headers=headers or {})


def test_remote_mcp_fail_closed_without_key():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, api_key="")
        with _Server(app) as srv:
            status, body = _rpc(srv, "tools/list")
            assert status == 503 and body["code"] == "mcp_no_api_key", body
            status, body = srv.post("/api/agent/ask",
                                    {"question": "how many customers?"})
            assert status == 503, body


def test_remote_mcp_auth_tools_and_ask():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, api_key="test-secret-key")
        with _Server(app) as srv:
            assert _rpc(srv, "tools/list")[0] == 401
            assert _rpc(srv, "tools/list",
                        headers={"X-API-Key": "wrong"})[0] == 401
            status, init = _rpc(srv, "initialize", headers=KEY)
            assert status == 200
            assert init["result"]["serverInfo"]["name"] == "ocientai"
            status, tools = _rpc(srv, "tools/list", headers=KEY)
            names = {t["name"] for t in tools["result"]["tools"]}
            assert {"ask", "agent_ask", "catalog"} <= names
            assert "run_all" not in names  # heavy gated by default
            status, ask = _rpc(srv, "tools/call", {
                "name": "ask",
                "arguments": {"question": "how many customers are there?"}},
                headers=KEY)
            assert status == 200, ask
            assert ask["result"]["structuredContent"]["rows"] == [[200]]
            # notification -> 202, no body result
            status, _ = srv.post("/mcp", {
                "jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=KEY)
            assert status == 202
            audit = [a for a in app.store.audit() if a["action"] == "mcp:ask"]
            assert audit and "question_hash" in audit[0]["detail"]
            assert "how many customers" not in audit[0]["detail"]


def test_remote_mcp_heavy_gated_and_byte_cap():
    with tempfile.TemporaryDirectory() as tmp:
        mcp = {"remote_enabled": True, "allow_insecure": False,
               "allow_heavy_tools": False, "max_rows": 2,
               "max_result_bytes": 4096, "rate_limit_per_minute": 60,
               "audit_hash_question": True}
        app = make_app(tmp, run_all=True, api_key="test-secret-key", mcp=mcp)
        with _Server(app) as srv:
            status, resp = _rpc(srv, "tools/call",
                                {"name": "run_all", "arguments": {}},
                                headers=KEY)
            assert status == 200 and resp["result"]["isError"], resp
            assert "disabled" in resp["result"]["content"][0]["text"]
            status, resp = _rpc(srv, "tools/call", {
                "name": "ask",
                "arguments": {"question": "customers by city"}}, headers=KEY)
            payload = resp["result"]["structuredContent"]
            assert len(payload.get("rows") or []) <= 2, payload


def test_remote_mcp_tenant_isolation():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, api_key="test-secret-key")
        created = app.tenants.create("acme")
        with _Server(app) as srv:
            # bad tenant key -> 403, never falls back to default
            status, _ = _rpc(srv, "tools/list", headers={
                **KEY, "X-Tenant-Id": "acme", "X-Tenant-Key": "wrong"})
            assert status == 403
            status, resp = _rpc(srv, "tools/call", {
                "name": "catalog", "arguments": {}}, headers={
                **KEY, "X-Tenant-Id": "acme",
                "X-Tenant-Key": created["api_key"]})
            assert status == 200, resp
            # tenant store is separate: its catalog was not populated by
            # the default tenant's run_all (no cross-tenant leak)
            tables = resp["result"]["structuredContent"].get("tables") or []
            assert tables == [], tables


def test_agent_orchestrator_mock_and_validator_clarify():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, api_key="test-secret-key")
        with _Server(app) as srv:
            status, body = srv.post("/api/agent/ask", {
                "question": "how many customers are there?"}, headers=KEY)
            assert status == 200, body
            assert body["rows"] == [[200]] and body["clarify"] is False
            assert [s["agent"] for s in body["steps"]] == [
                "planner", "sql", "validator", "insight"]
            assert "200" in body["insight"] or "1 row" in body["insight"]
            status, resp = _rpc(srv, "tools/call", {
                "name": "agent_ask",
                "arguments": {"question": "how many orders are there?"}},
                headers=KEY)
            assert status == 200
            assert resp["result"]["structuredContent"]["rows"]
        from ocientai.services.agents import ValidatorAgent
        verdict = ValidatorAgent().validate(app, {
            "confidence": 0.1, "sql": "SELECT 1", "rows": [[1]]})
        assert verdict["action"] == "clarify" and not verdict["ok"]


def test_digest_anomaly_agents_mock():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        from ocientai.services.agents import AnomalyAgent, DigestAgent
        digest = DigestAgent().run(app)
        assert digest["agent"] == "digest" and digest["digest_markdown"]
        anomaly = AnomalyAgent().run(app)
        assert anomaly["agent"] == "anomaly" and "alerts" in anomaly
        from ocientai.services.automation import build_scheduler
        object.__setattr__(app.config, "agents", {
            **(app.config.agents or {}),
            "digest_schedule": "0 7 * * *",
            "anomaly_schedule": "0 * * * *"})
        scheduler = build_scheduler(app)
        assert "agent_digest" in scheduler.jobs
        assert "agent_anomaly" in scheduler.jobs


if __name__ == "__main__":
    run_tests(globals())
