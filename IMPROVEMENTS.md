# Improvements audit — speed, scale, automations (v1.4.0)

Re-checked top to bottom for missed ideas. Done = implemented + tested;
deferred = listed with reason so nothing is silently dropped.

## Done — performance / scale
- [x] DB connection pooling (bounded, timeout/backpressure, stats) for
      SQLite + generic DB-API adapters — `[performance] pool_size`
- [x] Parallel metadata profiling (thread pool, `profile_workers`)
- [x] Incremental profiling: fingerprint = row count + MAX(TimeKey) +
      schema hash; unchanged tables skipped entirely
- [x] Store: WAL journal, synchronous=NORMAL, busy_timeout, page cache,
      indexes on hot columns, parameterised SQL throughout (sqlite3
      prepared-statement cache), in-memory catalog/glossary/examples/
      metrics caches invalidated on write
- [x] Retrieval: BM25 inverted index (idf/postings precomputed) +
      content-hash index cache with automatic invalidation
- [x] Batch embeddings (`embedding_batch_size` texts per request)
- [x] Concurrent question handling with bounded semaphore backpressure
      (`max_concurrent_questions`); ThreadingHTTPServer already threaded
- [x] Streaming chat via SSE (`POST /api/chat/stream`: status/result/done)
- [x] Result pagination (`page`/`page_size` on `/api/chat`)
- [x] Streaming CSV/JSONL/JSON export (`POST /api/export`, validated
      read-only SQL or question, `export_row_limit` cap, chunked writes)
- [x] Pre-warming caches at startup (`prewarm`)
- [x] Benchmark: `make bench` / `ocientai bench` (ask p50/p95, store load,
      profiling tables/sec)

## Done — data scale
- [x] Partition-aware profiling: sample newest TimeKey/date partitions first
- [x] Pushdown aggregates: all profile stats computed in the DB
- [x] Approximate counts from catalog stats (Postgres reltuples, MySQL
      table_rows, SQL Server sys.partitions, Db2 SYSCAT CARD, SQLite
      sqlite_stat1; Ocient falls back to exact/fingerprint)
- [x] Sampling strategy per table size: exact / capped sample /
      sqrt-scaled huge-table sample

## Done — automations
- [x] In-app cron scheduler (`[automation]`, 5-field cron): nightly
      Run All, drift, hourly anomaly, daily digest, weekly retrain-check;
      `ocientai schedule [--run-due]` for system cron; serve-mode thread
      when `scheduler_enabled = true`
- [x] Auto-approve history candidates above score threshold
      (`auto_approve_threshold`, default 0 = off)
- [x] Auto-glossary/metrics refresh after drift update
      (`auto_glossary_on_drift`)
- [x] Generic alert webhooks (HTTP POST JSON: drift, anomaly, digest,
      run-all, retrain-recommended)
- [x] Health + readiness endpoints (`/api/health`, `/api/ready`)
- [x] Prometheus metrics (`/metrics`)
- [x] Backup/restore CLI for the metadata store (`ocientai backup|restore`,
      online SQLite backup API)

## Deferred (with reasons)
- [ ] True token-by-token LLM streaming — provider-dependent; SSE stages
      shipped, token deltas need Ollama/vLLM streaming client work
- [ ] Async (asyncio) API rewrite — threaded server + semaphore covers
      current load; rewrite risk > benefit for stdlib core
- [ ] Redis/distributed cache + multi-instance scheduler locking —
      single-node design; add when deploying >1 replica
- [ ] Materialised aggregate cache / result-set caching in the source DB —
      needs per-DB DDL rights; semantic cache already covers repeats
- [ ] HyperLogLog distinct sketches, t-digest quantiles — approx distinct
      from samples is labelled and sufficient until live huge-table data
- [ ] Query-plan cache / prepared-statement pool for generic DB-API —
      driver-dependent (psycopg prepare_threshold etc.); connection pool
      shipped first
- [ ] Auto-retrain execution (not just check) — needs GPU; check + webhook
      shipped so a GPU runner can subscribe
- [ ] Email/Slack/Teams native alerts — generic webhook covers all three
      via their incoming-webhook URLs
