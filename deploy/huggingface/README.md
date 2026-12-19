---
title: OcientAI
emoji: 🗄️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# OcientAI on Hugging Face Spaces (free)

Lightweight SQL chatbot: ask questions in English/Tamil, get SQL, answers
or charts. Runs the full app + a small open model
(`qwen2.5-coder:3b` via Ollama) inside this Space — no GPU, no API key,
₹0 on the free CPU tier.

- First boot pulls/builds everything; the sample database is created and
  **Run All** (metadata + profiling + glossary + few-shot examples) runs
  automatically, so the chatbot answers immediately.
- Free Spaces sleep after inactivity and wake on the next visit
  (first answer after wake can take a minute or two — model reload).
- Storage is ephemeral on the free tier: sample data and metadata are
  recreated on restart. Do not put real credentials/data here; use the
  laptop + Cloudflare Tunnel mode (see `deploy/cloudflare-tunnel.md`)
  for a real database.
- Optional secret `OA_API_KEY` (Space → Settings → Variables and secrets)
  turns on API-key auth. Leave unset for a public demo.

Source: https://github.com/CrazyPraveen/QueryMitra (repo rename to
OcientAI pending) — deployment steps in `DEPLOY.md`.
