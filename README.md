# QueryMitra

Free, open-source, lightweight SQL chatbot. Connect any database (Ocient first),
click **Run All**, then ask questions in plain language and get the right output —
SQL only, a plain-text answer, a table, or a chart — based on intent.

Everything is config-driven: change the LLM model/provider or database adapter in
`config/app.toml` (or via `QM_*` environment variables). No hardcoding, strict
structured output, ports-and-adapters architecture, stdlib-first core.

## Quick start (no dependencies, no GPU)

```bash
make demo          # creates a sample Ocient-like DB, runs metadata+profiling+glossary, asks a question
make test          # run the test suite
make serve         # web UI + API on http://localhost:8765
```

Or manually:

```bash
PYTHONPATH=src python3 -m querymitra.cli init-sample --db data/sample.db
PYTHONPATH=src QM_LLM_PROVIDER=mock python3 -m querymitra.cli run-all --db data/sample.db
PYTHONPATH=src QM_LLM_PROVIDER=mock python3 -m querymitra.cli ask --db data/sample.db "how many customers are there?"
```

## Use a real open-source LLM

Install [Ollama](https://ollama.com), pull a model, point config at it:

```bash
ollama pull qwen2.5-coder:14b     # sweet spot; :7b for laptops, :32b for big GPUs
# config/app.toml already defaults to ollama + qwen2.5-coder:14b
```

Any OpenAI-compatible endpoint (vLLM, llama.cpp server, LM Studio) works too:
set `provider = "openai_compatible"` and `base_url` in `config/app.toml`.

## How it works

1. **Run Metadata** — schemas/tables/columns/keys/indexes (Ocient: + TimeKey,
   Clustering Key, semantic models).
2. **Run Profiling** — distinct counts + capped distinct values, null %, min/max,
   samples, PII tags, inferred joins.
3. **Run Glossary** — auto business terms, synonyms, metrics; human-editable.
4. **Chat** — intent router → hybrid retrieval (BM25 + optional embeddings) →
   schema linking + value grounding → dynamic few-shot → strict-JSON SQL
   generation → validation/guardrails → execution → self-correction on error →
   SQL / answer / table / chart by intent.
5. **Feedback** — approved queries become few-shot examples; ratings become a
   preference dataset for later QLoRA fine-tuning.

## API

`GET /api/health` · `POST /api/run/{metadata|profiling|glossary|all}` ·
`POST /api/chat {question}` · `GET /api/catalog` · `GET/PUT /api/glossary` ·
`POST /api/feedback` · `GET /api/history`

Stdlib HTTP server by default; `pip install querymitra[api]` for FastAPI.

## License

Apache-2.0. See `LICENSE`.
