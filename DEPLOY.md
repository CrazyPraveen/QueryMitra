# Deploying OcientAI — online options (Render-first free path)

The LLM is **not in Git** (weights are ~2 GB). Git holds code, config,
training data and the demo page. Pick a row:

| Option | Cost | Real model? | Best for |
|---|---|---|---|
| Hugging Face Space (`deploy/huggingface/`) | **paid PRO for Docker/Gradio** (verified 19 Dec 2026) | ✅ 3B inside | only if PRO already paid |
| GitHub Pages UI + `?backend=` | ₹0 | via backend | pretty front door |
| Laptop + Cloudflare Tunnel (`deploy/cloudflare-tunnel.md`) | ₹0 | ✅ local | real DB work |
| **Render (`deploy/render.yaml`) — recommended free** | ₹0 tier | ❌ mock/external API | app-only hosting, live demo |
| Railway (`deploy/railway.json`) | trial credits | ❌ mock/external API | quick trial |

## 1. Hugging Face Space — paid PRO required for Docker (not free)
> Correction (19 Dec 2026, verified on the account): Gradio/Docker Spaces require a paid PRO plan; only Static Spaces are free, and they cannot run the backend/model. Do not start a subscription just for this — use Render (section 4) for the free live app, or laptop + tunnel (section 3) for a real local model.
1. Create a free account at https://huggingface.co/join and verify email.
2. Go to https://huggingface.co/new-space → Space name: `OcientAI` →
   License: Apache 2.0 → **SDK: Docker** → Hardware: CPU (PRO plan)
   → Visibility: Public → **Create Space**.
3. Get the code in (either way):
   - **Upload:** Space → **Files** tab → **Add file → Upload files** →
     upload the whole repo contents, then move
     `deploy/huggingface/Dockerfile`, `deploy/huggingface/README.md`
     and `deploy/huggingface/entrypoint.sh` to the Space root
     (replacing the root `Dockerfile`/`README.md`).
   - **Git:** `git clone https://huggingface.co/spaces/<you>/OcientAI`,
     copy this repo in, copy the three files above to the root,
     commit and push (HF access token as password:
     Settings → Access Tokens → New token, role *write*).
4. Optional secret: Space → **Settings → Variables and secrets →
   New secret** → name `OA_API_KEY`, any long value. Unset = public demo.
5. Wait for the build (first build pulls the ~2 GB model — several
   minutes). App URL: `https://<you>-ocientai.hf.space`
   (Space page: `https://huggingface.co/spaces/<you>/OcientAI`).
6. Ask "How many customers?" — sample DB + Run All ran on boot.

**Honest limits:** CPU-only (answers take seconds-to-a-minute);
the Space **sleeps after inactivity**, first visit after sleep waits for
wake + model reload; storage is **ephemeral** (sample data recreated on
restart — never put real data/credentials here); Spaces are public by default.
For private/real-DB use, laptop + tunnel (section 3).

## 2. GitHub Pages UI pointing at your backend
```
https://crazypraveen.github.io/QueryMitra/?backend=https://<you>-ocientai.hf.space
```
Saved in localStorage; `?backend=` (empty) clears it and restores the
built-in demo engine. Set `OA_API_KEY`? Add `&key=<key>` once.
Backend sends CORS headers (`OA_CORS_ORIGINS`, default `*`; tighten to
your Pages origin in production). Pages alone cannot run Python/model.

## 3. Laptop + Cloudflare Tunnel (real database)
See `deploy/cloudflare-tunnel.md`: Ollama + `make serve` locally,
`cloudflared tunnel --url http://localhost:8765` for a free public URL.
Set `OA_API_KEY` before sharing. This is the mode for live Ocient work.

## 4. Render / Railway (app only)
- Render: **New → Blueprint** → pick this repo (`deploy/render.yaml`).
  Free RAM (~512 MB) cannot host the 3B model → starts in `mock` mode;
  set `OA_LLM_PROVIDER`/`OA_LLM_BASE_URL`/`OA_LLM_MODEL` to a free
  OpenAI-compatible model API for real answers. Sleeps when idle.
- Railway: **New Project → Deploy from GitHub repo**
  (`deploy/railway.json`). No permanent free tier — trial credits only.


## 5. Small models — yes, it works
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
