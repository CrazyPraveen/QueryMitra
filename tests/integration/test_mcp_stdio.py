"""MCP stdio JSON-RPC round-trip via a real subprocess."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, make_app, run_tests
from ocientai.mcp_server import TOOLS, handle


def _rpc(proc, payload):
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, "MCP server closed stdout unexpectedly"
    return json.loads(line)


def test_mcp_stdio_subprocess_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        db = app.adapter.path
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
               "OA_LLM_PROVIDER": "mock",
               "OA_STORE_PATH": app.config.store_path}
        proc = subprocess.Popen(
            [sys.executable, "-m", "ocientai.cli", "mcp", "--db", db],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=env, cwd=ROOT)
        try:
            init = _rpc(proc, {"jsonrpc": "2.0", "id": 1,
                               "method": "initialize", "params": {}})
            assert init["id"] == 1
            assert init["result"]["serverInfo"]["name"] == "ocientai"
            assert init["result"]["protocolVersion"]

            # notification: no response expected; next reply must be ping's
            proc.stdin.write(json.dumps({
                "jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            proc.stdin.flush()
            ping = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
            assert ping["id"] == 2 and ping["result"] == {}

            tools = _rpc(proc, {"jsonrpc": "2.0", "id": 3,
                                "method": "tools/list"})
            names = {t["name"] for t in tools["result"]["tools"]}
            assert {"ask", "catalog", "glossary", "metrics", "run_all",
                    "run_metadata", "anomaly_check"} <= names

            ask = _rpc(proc, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                              "params": {"name": "ask", "arguments": {
                                  "question": "how many customers are there?"}}})
            payload = ask["result"]["structuredContent"]
            assert payload["rows"] == [[200]]
            assert ask["result"]["content"][0]["type"] == "text"

            catalog = _rpc(proc, {"jsonrpc": "2.0", "id": 5,
                                  "method": "tools/call",
                                  "params": {"name": "catalog",
                                             "arguments": {}}})
            tables = {t["name"] for t in
                      catalog["result"]["structuredContent"]["tables"]}
            assert "orders" in tables

            unknown_tool = _rpc(proc, {"jsonrpc": "2.0", "id": 6,
                                       "method": "tools/call",
                                       "params": {"name": "nope",
                                                  "arguments": {}}})
            assert unknown_tool["error"]["code"] == -32602
            unknown_method = _rpc(proc, {"jsonrpc": "2.0", "id": 7,
                                         "method": "nope/nope"})
            assert unknown_method["error"]["code"] == -32601
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
        assert proc.returncode == 0


def test_mcp_handle_in_process_all_tools():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        for tool in TOOLS:
            args = {"question": "how many orders are there?"} \
                if tool["name"] in ("ask", "agent_ask") else {}
            resp = handle(app, {"jsonrpc": "2.0", "id": 1,
                                "method": "tools/call",
                                "params": {"name": tool["name"],
                                           "arguments": args}})
            assert "result" in resp, (tool["name"], resp)
            assert not resp["result"].get("isError"), tool["name"]
        # tool raising -> isError result, not a protocol crash
        resp = handle(app, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                            "params": {"name": "ask", "arguments": {}}})
        assert resp["result"]["isError"] is True
        assert handle(app, {"method": "notifications/x"}) is None


if __name__ == "__main__":
    run_tests(globals())
