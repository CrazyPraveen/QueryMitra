# OcientAI API reference (generated)

Regenerate: `python3 tools/generate_api_docs.py`.
Tenant isolation: send `X-Tenant-Id` + `X-Tenant-Key` headers;
wrong/missing key for a non-default tenant returns 403.

## GET endpoints

- `GET /`
- `GET /api/accuracy`
- `GET /api/active-learning`
- `GET /api/alerts`
- `GET /api/audit`
- `GET /api/benchmark`
- `GET /api/catalog`
- `GET /api/digest`
- `GET /api/documents`
- `GET /api/embed/widget`
- `GET /api/eval-report`
- `GET /api/glossary`
- `GET /api/glossary/conflicts`
- `GET /api/glossary/versions`
- `GET /api/health`
- `GET /api/history`
- `GET /api/history/candidates`
- `GET /api/improvements`
- `GET /api/metrics`
- `GET /api/openapi.json`
- `GET /api/osi`
- `GET /api/preflight`
- `GET /api/question-analytics`
- `GET /api/ready`
- `GET /api/saved-questions`
- `GET /api/scheduled-answers`
- `GET /api/scheduler/history`
- `GET /api/semantic/export`
- `GET /api/suggestions`
- `GET /api/synonym-proposals`
- `GET /api/tenant-metrics`
- `GET /api/tenants`
- `GET /api/ui-config`
- `GET /api/usage`
- `GET /metrics`

## POST endpoints (path-matched)

- `POST /api/accuracy/run`
- `POST /api/active-learning/label`
- `POST /api/agent/ask`
- `POST /api/anomaly-check`
- `POST /api/chart/export`
- `POST /api/chat`
- `POST /api/chat/stream`
- `POST /api/documents`
- `POST /api/documents/search`
- `POST /api/drift`
- `POST /api/export`
- `POST /api/feedback`
- `POST /api/golden`
- `POST /api/history/mine`
- `POST /api/loadtest`
- `POST /api/onboarding`
- `POST /api/osi/import`
- `POST /api/python-sandbox`
- `POST /api/saved-questions`
- `POST /api/scheduled-answers`
- `POST /api/semantic/import`
- `POST /api/synonym-proposals`
- `POST /api/tenants`
- `POST /api/voice`

Key endpoints: `/api/chat` (ask), `/api/run/*` (metadata/glossary/all), `/api/accuracy`, `/api/usage`, `/api/tenant-metrics` (usage+accuracy+questions per tenant), `/api/ui-config` (config/ui.toml text), `/metrics` (Prometheus text).

## Remote MCP + agents (v1.15.0)

Remote MCP: `POST /mcp` JSON-RPC (`initialize`, `ping`, `tools/list`,
`tools/call`, notifications) with the same tools as stdio (`ask`,
`agent_ask`, `glossary`, `metrics`, `catalog`, `anomaly_check`;
`run_all`/`run_metadata` only when `[mcp] allow_heavy_tools=true`).
Fail-closed: remote MCP returns 503 until `OA_API_KEY` is set in the
environment (never commit a key), unless `[mcp] allow_insecure=true`
for local dev only. Send `Authorization: Bearer <key>` (or
`X-API-Key`), plus `X-Tenant-Id`/`X-Tenant-Key` for a tenant. Every
call is tenant-isolated, rate-limited per tenant+IP, row/byte capped
(`[mcp] max_rows`/`max_result_bytes`) and audit-logged (question
stored as a hash by default).

```bash
curl -s https://ocientai.onrender.com/mcp \
  -H "Authorization: Bearer $OA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

MCP client config (remote HTTP server):

```json
{"mcpServers": {"ocientai": {
  "url": "https://ocientai.onrender.com/mcp",
  "headers": {"Authorization": "Bearer ${OA_API_KEY}"}}}}
```

Agent layer: `POST /api/agent/ask {question}` (same auth) runs
planner -> SQL -> validator -> insight with `[agents]` step/time/
token budgets; low confidence clarifies instead of answering
confidently wrong. Proactive `DigestAgent`/`AnomalyAgent` run on the
existing scheduler when `[agents] digest_schedule`/
`anomaly_schedule` are set, notifying via the existing webhook.
