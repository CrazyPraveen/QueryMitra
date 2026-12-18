# Changelog

## 0.1.0 — 2026-12-19
- Project foundation: pyproject, README, LICENSE (Apache-2.0), CI, Makefile, Docker.
- SQLite metadata store: catalog, glossary (versioned, human edits win), examples, history, feedback, runs.
- DB adapters: SQLite (reference), generic DB-API for Ocient/Postgres/MySQL via information_schema
  (+ Ocient TimeKey/Clustering/semantic extras, best-effort). Sample Ocient-like dataset.
- Run Metadata / Profiling (distinct counts + capped values, null %, min/max, samples, PII tags,
  join inference) / Glossary (auto terms/synonyms/metrics) / Run All with seed few-shot examples.
- Retrieval: BM25 schema linking, value grounding, dynamic few-shot; embeddings optional via config.
- LLM adapters: Ollama, OpenAI-compatible/vLLM, deterministic mock. Strict JSON structured output.
- Chat engine: intent router (sql/answer/chart/table/explain/compare/metadata), SQL guardrails
  (read-only, LIMIT, Ocient warnings), execution + self-correction.
- API (stdlib HTTP + optional FastAPI), vanilla-JS frontend with Run buttons and bar charts.
- Feedback learning (approved -> few-shot), eval harness (execution accuracy), SFT export for QLoRA.
