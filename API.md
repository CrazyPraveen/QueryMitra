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
- `GET /api/catalog`
- `GET /api/digest`
- `GET /api/eval-report`
- `GET /api/glossary`
- `GET /api/glossary/conflicts`
- `GET /api/health`
- `GET /api/history`
- `GET /api/history/candidates`
- `GET /api/metrics`
- `GET /api/osi`
- `GET /api/preflight`
- `GET /api/question-analytics`
- `GET /api/ready`
- `GET /api/saved-questions`
- `GET /api/suggestions`
- `GET /api/tenant-metrics`
- `GET /api/tenants`
- `GET /api/ui-config`
- `GET /api/usage`
- `GET /metrics`

## POST endpoints (path-matched)

- `POST /api/accuracy/run`
- `POST /api/active-learning/label`
- `POST /api/anomaly-check`
- `POST /api/chat`
- `POST /api/chat/stream`
- `POST /api/drift`
- `POST /api/export`
- `POST /api/feedback`
- `POST /api/golden`
- `POST /api/history/mine`
- `POST /api/loadtest`
- `POST /api/onboarding`
- `POST /api/osi/import`
- `POST /api/saved-questions`
- `POST /api/tenants`
- `POST /api/voice`

Key endpoints: `/api/chat` (ask), `/api/run/*` (metadata/glossary/all), `/api/accuracy`, `/api/usage`, `/api/tenant-metrics` (usage+accuracy+questions per tenant), `/api/ui-config` (config/ui.toml text), `/metrics` (Prometheus text).
