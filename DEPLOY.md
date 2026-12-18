# Deploying OcientAI

## 1. GitHub Pages — static demo (free, 1 click)
The `docs/` folder is a self-contained demo UI with sample data (no backend).
Repo → Settings → Pages → Source: "Deploy from a branch" → Branch: `main`, folder: `/docs` → Save.
Live on GitHub Pages (URL updates after the repo is renamed to OcientAI in Settings).

GitHub Pages only serves static files — it cannot run the Python backend or an LLM.
Use it as the public demo/showcase link.

## 2. Full app — anywhere with Python or Docker
```bash
make serve                 # http://localhost:8765 (stdlib only, no installs)
docker build -t ocientai . && docker run -p 8765:8765 ocientai
```
Free/cheap hosts that run the Dockerfile: Hugging Face Spaces (Docker SDK),
Render, Railway, Fly.io, or any small VPS. Set `OA_API_KEY` for auth and point
`OA_LLM_BASE_URL` at your model server.

## 3. Small models — yes, it works
Model choice is config-only (`config/app.toml` or env `OA_LLM_MODEL`):

| Model | Size (Q4) | Runs on | Quality for SQL |
|---|---|---|---|
| qwen2.5-coder:1.5b | ~1 GB | any laptop / Raspberry Pi-class | simple queries only |
| qwen2.5-coder:3b | ~2 GB | laptop CPU | decent, good router/summariser |
| qwen2.5-coder:7b | ~4.7 GB | laptop 8 GB+ RAM/GPU | good default for local |
| qwen2.5-coder:14b | ~9 GB | 16 GB RAM or GPU | recommended sweet spot |
| qwen2.5-coder:32b | ~20 GB | 24 GB+ GPU | best open option |

```bash
ollama pull qwen2.5-coder:7b
OA_LLM_MODEL=qwen2.5-coder:7b make serve
```
No model at all? `OA_LLM_PROVIDER=mock` runs the built-in heuristic provider
(demo/eval only). Glossary + schema linking + few-shot examples carry much of
the accuracy, which is why smaller models stay usable.

## Supported databases (adapter matrix)

Set `OA_DB_ADAPTER` + `OA_DB_DSN` (+ `OA_DB_NAME`); install the matching
extra. Full details in README "Supported databases".

| Adapter | Extra | Notes |
|---|---|---|
| ocient | `[ocient]` | information_schema + sys catalog, TimeKey warnings |
| postgres | `[postgres]` | information_schema, LIMIT |
| mysql | `[mysql]` | information_schema, backtick quoting |
| db2 | `[db2]` | SYSCAT catalog, FETCH FIRST |
| sqlserver | `[sqlserver]` | information_schema + sys.indexes, TOP, [brackets] |
| mongodb | `[mongodb]` | schema inferred from sampled documents; SQL→aggregation translation, read-only |
| sqlite/duckdb | — / `[duckdb]` | local file |
