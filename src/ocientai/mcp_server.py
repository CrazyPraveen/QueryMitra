"""MCP server: stdio + remote HTTP share one tool dispatch.

Exposes OcientAI as tools for MCP clients (AI agents / editors):
  ask, agent_ask, run_metadata, run_all, glossary, metrics, catalog,
  anomaly_check
Stdio: `ocientai mcp --db data/sample.db` (local, trusted).
Remote: POST /mcp JSON-RPC (see api/server.py) — auth fail-closed,
tenant-isolated, read-only by default, run_all/run_metadata gated by
config [mcp] + the shared heavy-op budget, row/byte caps and an audit
entry on every call. Protocol: initialize, tools/list, tools/call,
ping, notifications/*. No extra dependencies.
"""
import hashlib
import json
import sys
import time

TOOLS = [
    {"name": "ask", "description": "Ask a natural-language question about the "
     "connected database; returns SQL/answer/chart by intent with provenance.",
     "inputSchema": {"type": "object", "properties": {
         "question": {"type": "string"}, "session_id": {"type": "string"}},
         "required": ["question"]}},
    {"name": "agent_ask", "description": "Agent layer: planner -> SQL -> "
     "validator -> insight; clarifies instead of confident-wrong answers.",
     "inputSchema": {"type": "object", "properties": {
         "question": {"type": "string"}, "session_id": {"type": "string"}},
         "required": ["question"]}},
    {"name": "run_metadata", "description": "Fetch DB metadata into the catalog.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "run_all", "description": "Run metadata+profiling+glossary+examples.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "glossary", "description": "List auto/human glossary terms.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "metrics", "description": "List semantic metrics.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "catalog", "description": "Tables/columns/joins catalog.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "anomaly_check", "description": "Check key metrics vs baseline; "
     "returns proactive alerts.", "inputSchema": {"type": "object", "properties": {}}},
]

HEAVY_TOOLS = {"run_all": "all", "run_metadata": "metadata"}


def _mcp_cfg(app, name, default):
    config = getattr(app, "config", None)
    return (getattr(config, "mcp", None) or {}).get(name, default)


def _cap_payload(app, payload):
    """Row + byte caps on every tool result (v1.14.4 budgets reused)."""
    row_cap = max(1, int(_mcp_cfg(app, "max_rows", 200)))
    byte_cap = max(1024, int(_mcp_cfg(
        app, "max_result_bytes",
        app.config.perf_flag("result_byte_limit", 8388608))))
    truncated = False
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        if len(payload["rows"]) > row_cap:
            payload = {**payload, "rows": payload["rows"][:row_cap],
                       "rows_truncated": True,
                       "total_rows": len(payload["rows"])}
            truncated = True
    if isinstance(payload, list) and len(payload) > row_cap:
        payload = payload[:row_cap]
        truncated = True
    text = json.dumps(payload, default=str)
    if len(text.encode()) > byte_cap:
        text = text.encode()[:byte_cap].decode("utf-8", "ignore")
        truncated = True
        payload = {"truncated": True, "max_result_bytes": byte_cap,
                   "preview": text[:2000]}
        text = json.dumps(payload, default=str)
    rows = len(payload["rows"]) if isinstance(payload, dict) \
        and isinstance(payload.get("rows"), list) else (
            len(payload) if isinstance(payload, list) else 0)
    return payload, text, rows, truncated


def call_tool(app, name: str, args: dict, *, remote: bool = False):
    """Shared tool dispatch for stdio and remote HTTP."""
    if name in HEAVY_TOOLS:
        if remote and not _mcp_cfg(app, "allow_heavy_tools", False):
            raise PermissionError(
                f"{name} is disabled for remote MCP "
                "(config [mcp] allow_heavy_tools=false)")
        return app.run(HEAVY_TOOLS[name])  # heavy-op semaphore inside
    if name == "ask":
        if not args.get("question"):
            raise ValueError("question is required")
        return app.chat(args["question"],
                        session_id=args.get("session_id", ""))
    if name == "agent_ask":
        if not args.get("question"):
            raise ValueError("question is required")
        from ocientai.services.agents import agent_ask
        return agent_ask(app, args["question"],
                         session_id=args.get("session_id", ""))
    if name == "glossary":
        return app.glossary()
    if name == "metrics":
        return app.store.load_metrics()
    if name == "catalog":
        return app.catalog()
    if name == "anomaly_check":
        from ocientai.services.watcher import check_anomalies
        return check_anomalies(app.adapter, app.store, app.config)
    raise KeyError(name)


def handle(app, request: dict, *, remote: bool = False,
           tenant_id: str = "default", actor: str = "mcp") -> dict | None:
    method, rid = request.get("method"), request.get("id")
    params = request.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05",
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "ocientai", "version": "1.15.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        tools = TOOLS if not remote or _mcp_cfg(
            app, "allow_heavy_tools", False) else [
                t for t in TOOLS if t["name"] not in HEAVY_TOOLS]
        result = {"tools": tools}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        started = time.monotonic()
        status, rows, nbytes = 200, 0, 0
        if name not in {t["name"] for t in TOOLS}:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602,
                              "message": f"unknown tool {name}"}}
        try:
            view = app.tenant_view(tenant_id)
            payload = call_tool(view, name, args, remote=remote)
            payload, text, rows, _trunc = _cap_payload(view, payload)
            nbytes = len(text.encode())
            result = {"content": [{"type": "text", "text": text}],
                      "structuredContent": payload
                      if isinstance(payload, dict) else {"items": payload}}
        except KeyError:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602,
                              "message": f"unknown tool {name}"}}
        except Exception as exc:
            status = int(getattr(exc, "status", 0) or
                         (403 if isinstance(exc, PermissionError) else 500))
            result = {"content": [{"type": "text",
                                   "text": f"error: {exc}"}],
                      "isError": True}
        if remote and app.config.audit_log:
            try:
                detail = {"tenant": tenant_id, "tool": name,
                          "duration_ms": round(
                              (time.monotonic() - started) * 1000),
                          "rows": rows, "bytes": nbytes}
                if args.get("question"):
                    detail["question_hash"] = hashlib.sha256(
                        str(args["question"]).encode()).hexdigest()[:16] \
                        if _mcp_cfg(app, "audit_hash_question", True) \
                        else str(args["question"])[:200]
                app.tenant_view(tenant_id).store.add_audit(
                    actor, f"mcp:{name}", status, json.dumps(detail))
            except Exception:
                pass  # audit must never kill the call
    elif method and method.startswith("notifications/"):
        return None
    else:
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601,
                          "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def serve_stdio(app, stdin=None, stdout=None) -> None:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle(app, request)
        if response is not None:
            stdout.write(json.dumps(response, default=str) + "\n")
            stdout.flush()


if __name__ == "__main__":
    from ocientai.api.server import App
    from ocientai.config import load_config
    serve_stdio(App(load_config(), "data/sample.db"))
