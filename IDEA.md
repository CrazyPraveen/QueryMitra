# QueryMitra — free, open-source, lightweight SQL chatbot

Goal: connect any database (Ocient first), click Run All, then ask questions in plain language and get the right output: SQL only, a plain-text answer, a table, a chart, or an explanation — based on intent.

## One-click onboarding
- **Run Metadata**: fetch databases/schemas/tables/views/columns/types/keys/indexes; for Ocient also TimeKey, Clustering Key, secondary indexes, semantic models (sys.semantic_*), and MCP tools (sys.mcp_tools).
- **Run Profiling**: per column store row count, distinct count, capped distinct values (low-cardinality only), null %, min/max, sample values, value patterns, inferred foreign keys / join graph, PII tags. Never store unbounded distinct values from huge tables; sample and cap.
- **Run Glossary**: auto-generate business terms, synonyms, metric definitions and descriptions from names, comments, semantic models and profiling; human-editable, versioned.
- **Run Examples**: seed few-shot question→SQL pairs from semantic models, query history (with permission) and templates; verified user-approved queries are added continuously.
- **Run All**: metadata → profiling → glossary → embeddings → examples → health check, with progress, logs, retry and incremental refresh (only changed objects).

## GenAI architecture
- Intent router: sql_only | answer | chart | table | explain | compare | metadata_question.
- Hybrid RAG: BM25 sparse + dense embeddings (bge-small) over schema, glossary, values and examples; cross-encoder reranker.
- Schema linking: retrieve only relevant tables/columns; complete join paths from the FK graph.
- Value grounding: match user literals to real distinct values stored during profiling.
- Dynamic few-shot: retrieve similar verified question→SQL pairs per question.
- Structured generation: JSON output {sql, explanation, chart_spec, confidence, assumptions}; constrained/validated with sqlglot AST checks.
- Guardrails: read-only, allow-listed statements, LIMIT injection, timeout, row cap, PII masking, Ocient rule: warn/require TimeKey + Clustering Key filters on big tables.
- Self-correction: execute → on error feed DB error back → regenerate (max 2 retries). Self-consistency voting only for hard/ambiguous questions.
- Semantic cache for repeated questions; full tracing/observability of prompts, retrieved context, SQL, latency and feedback.
- Evals: execution accuracy on a golden question set per database; regression-test every prompt/model change.

## Models (free / open source)
- Default SQL model: Qwen2.5-Coder-14B-Instruct, GGUF Q4_K_M (~9 GB) via Ollama locally / vLLM on a server. Sweet spot for speed vs accuracy.
- Laptop tier: Qwen2.5-Coder-7B-Instruct Q4 (~4.7 GB).
- Server tier: Qwen2.5-Coder-32B-Instruct Q4 (~20 GB) when a 24 GB+ GPU is available.
- Router/summariser: Qwen2.5-3B/7B-Instruct or reuse the coder model.
- Embeddings: bge-small-en-v1.5. Reranker: bge-reranker-base.
- Later fine-tuning: QLoRA SFT on verified question→SQL pairs from real usage, then DPO/preference tuning from thumbs-up/down; distil hard-query behaviour from the 32B into the 14B/7B. Do not fine-tune on day one — RAG + glossary + few-shot first.

## Stack
FastAPI + React, SQLite for metadata/glossary/examples, LanceDB or pgvector for embeddings, sqlglot for parsing/validation, Apache ECharts for charts, Ollama (dev) / vLLM or llama.cpp (prod). DB adapters: Ocient (pyocient/JDBC/MCP), Postgres, MySQL, SQLite, DuckDB, Snowflake, BigQuery.

## Output behaviour
- "Give me SQL for…" → SQL only, formatted, with assumptions noted.
- "How many / what is…" → plain-text answer with the number, SQL shown collapsibly.
- "Show trend / compare / top N" → chart + table + one-line insight.
- Ambiguous → ask one clarifying question with options instead of guessing.
