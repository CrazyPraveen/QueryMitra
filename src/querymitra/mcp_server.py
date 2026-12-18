"""MCP-compatible stdio server (JSON-RPC 2.0, newline-delimited).

Exposes QueryMitra as tools for MCP clients (AI agents / editors):
  ask, run_metadata, run_all, glossary, metrics, catalog, anomaly_check
Run: `querymitra mcp --db data/sample.db` (or `python -m querymitra.mcp_server`).
Protocol: initialize, tools/list, tools/call, ping. No extra dependencies.
"""
import json
import sys

TOOLS = [
    {"name": "ask", "description": "Ask a natural-language question about the "
     "connected database; returns SQL/answer/chart by intent with provenance.",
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


def handle(app, request: dict) -> dict | None:
    method, rid = request.get("method"), request.get("id")
    params = request.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05",
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "querymitra", "version": "1.2.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            if name == "ask":
                payload = app.engine.ask(args["question"],
                                         session_id=args.get("session_id", ""))
            elif name == "run_metadata":
                payload = app.run("metadata")
            elif name == "run_all":
                payload = app.run("all")
            elif name == "glossary":
                payload = app.glossary()
            elif name == "metrics":
                payload = app.store.load_metrics()
            elif name == "catalog":
                payload = app.catalog()
            elif name == "anomaly_check":
                from querymitra.services.watcher import check_anomalies
                payload = check_anomalies(app.adapter, app.store, app.config)
            else:
                return {"jsonrpc": "2.0", "id": rid,
                        "error": {"code": -32602, "message": f"unknown tool {name}"}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": rid,
                    "result": {"content": [{"type": "text", "text": f"error: {exc}"}],
                               "isError": True}}
        result = {"content": [{"type": "text",
                               "text": json.dumps(payload, default=str)}],
                  "structuredContent": payload if isinstance(payload, dict) else
                  {"items": payload}}
    elif method and method.startswith("notifications/"):
        return None
    else:
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": f"unknown method {method}"}}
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
    from querymitra.api.server import App
    from querymitra.config import load_config
    serve_stdio(App(load_config(), "data/sample.db"))
