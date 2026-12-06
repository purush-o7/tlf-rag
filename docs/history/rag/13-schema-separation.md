# Domain-separated database schemas (IMPLEMENTED)

Status: **implemented 2026-07-26.** Goal: split the DB into clear **Postgres schemas (namespaces)** by
domain. Maps onto the modular engines in `12-runtime-engines-and-caching.md`; lands the book-RAG
redesign (`10-book-schema-redesign.md`) in its own namespace. **Corpus + embeddings stay GLOBAL/shared.**

## What landed (migrations `e1f2a3b4c5d6` → `40a551a3fc5a`)
- **6 schemas** created; all 47 existing tables moved via `ALTER TABLE … SET SCHEMA` (metadata-only;
  cross-schema FKs preserved by OID). Models set `__table_args__ = {"schema": …}`; every `ForeignKey`
  target is schema-qualified. Auto-named indexes realigned to `ix_<schema>_<table>_<col>`.
- **Engine**: `db_manager` sets a broad `search_path` (all six schemas + public) so bare-name raw SQL
  still resolves; the ORM emits qualified names. Alembic env: `include_schemas=True`, an
  `include_object` hook ignores `public.alembic_version`, `version_table_schema="public"`.
- **knowledge**: `book_chunks` gained first-class retrieval columns (concept/category/**lens**/psychology,
  **tags**/signals/keywords_chart/keywords_news `text[]` + GIN(tags)); new `lens_defs`,
  **`tag_vocab`** (canonical + 1024-dim embedding + lens, HNSW cosine), `tag_map` (raw→canonical).
- **analysis**: added `ai_tool_calls` (first-class tool-call audit — was JSONB-only on `ai_messages`),
  `predictions`, `analysis_cache` (market-state-keyed + optional embedding for semantic cache),
  `engine_cache`. **market**: added `calendar`, `market_state` (the market-state version token).
- **Backend book ingestion removed** (endpoints create/delete, `book_service` write half,
  `rag/{pipeline,parsing,enrichment,chunking,models,prompts}`, the Dramatiq `ingest_book` actor).
  `/books` now exposes list/get/search only; retrieval kept + repointed to the new columns.
- **External feeder** `books/feeder/load_knowledge.py` loads the whole corpus into `knowledge`
  (reuses `testbed.store.build()` + cached embeddings): 45 documents, **12,756 chunks**, 8,040
  tag_vocab, 10,637 tag_map, 15 lenses. Idempotent clean-rebuild; the backend never runs it.

## Still open
- **Retrieval port**: the backend still uses the older dense/sparse/hybrid retriever. The validated
  enriched-query flow (frame → resolve in-lens `tag_vocab` → enrich → semantic pool → weighted RRF,
  `testbed/PIPELINE.md`) is now *supported* by the schema (`tag_vocab` + `book_chunks.lens/tags`) but
  not yet wired. This is the "wire it properly" next step.
- **Per-schema grants / least-privilege roles**: deferred — needs per-service DB roles AND the app
  connecting as different roles per domain; today everything shares one connection/user, so unused
  roles would add complexity without benefit. Do this when services are split (doc §"Migration path" step 6).
- Pre-existing (unrelated) autogenerate noise remains on `instrument_metrics`/`watchlists`
  (`compare_server_default` + a unique-index-vs-constraint quirk) — predates this work.

## Current state (what exists today)
- **One database** (`manthan_central`), **one `public` schema**, multi-tenancy via a **`tenant_id`
  column** on tenant tables (per `CLAUDE.md`).
- The `models/central/` vs `models/tenant/` split is **code organization only** (presence of
  `tenant_id`) — **not** physical schemas or separate DBs.
- **Schemas are orthogonal to tenant_id**: a Postgres schema separates *domains*; `tenant_id` still
  separates *tenants* within a domain. Both stay. Global tables (corpus, market ref data) have no
  `tenant_id`; tenant tables keep theirs.

## Current 44 tables → target schema mapping

### `identity` — auth, users, RBAC  *(global)*
`tenants` · `users` · `roles` · `permissions` · `refresh_tokens`

### `knowledge` — RAG corpus & retrieval
- **GLOBAL corpus (no tenant_id):** `book_documents` · `book_sections` · `book_chunks`
  *(the #10 redesign; embeddings global/shared, one house-embedded copy for all tenants)*
- **ADD:** `lens_defs` · `tag_vocab` (Opus taxonomy) · `tag_map`
- **Tenant KB (tenant_id):** `knowledge_documents` · `knowledge_chunks`
  *(users' own notes/docs — same domain, distinguished from the global corpus by `tenant_id`)*

### `market` — instruments & market data  *(global)*
- `instruments` · `instrument_metrics` · `mf_instruments`
- **ADD:** `calendar` (NSE hours/holidays) · `market_state` (holds the `market_state_version` token, doc #12)

### `analysis` — AI outputs & cache  *(tenant-scoped)*
- `ai_conversations` · `ai_messages` · `ai_decisions` · `ai_logs` · `analyst_picks` · `analyst_runs`
- **ADD:** `analysis_cache` (market-state-keyed, doc #12) · `engine_cache` · `predictions`

### `trading` — the trading platform (orders/portfolio/strategy)  *(tenant-scoped)*
`orders` · `trades` · `signals` · `positions` · `holdings` · `strategies` · `backtest_runs` ·
`gtt_orders` · `broker_accounts` · `broker_credentials` · `paper_accounts` · `watchlists` ·
`watchlist_items` · `watchlist_memberships` · `alert_rules` · `kite_alerts` · `journal_entries` ·
`risk_limits` · `mf_holdings` · `mf_orders` · `mf_sips`

### `platform` — cross-cutting  *(mixed)*
`audit_logs` · `notifications` · `notification_channels` · `telegram_links` · `app_config`

## Why schemas (the "clear spacing")
- **Clear ownership & boundaries** — each schema = one domain = (mostly) one engine.
- **Least-privilege DB roles** — retrieval service *reads* `knowledge`; ingestion *writes* it; the
  analysis service reads `market`+`knowledge`, writes `analysis`; the trading app owns `trading`.
- **Independent migrations** — a change in `trading` never churns `knowledge`.
- **Explicit global-vs-tenant** — `knowledge`(corpus) + `market` are global; `analysis`/`trading`/
  tenant-KB carry `tenant_id`.

## Engine ↔ schema mapping (doc #12)
| engine | schema |
|---|---|
| Identity / auth / BYOK | `identity` (BYOK config in `identity` or `platform.app_config`) |
| Framework Retrieval (book-RAG) | `knowledge` |
| Market Data + Sentiment | `market` |
| Intent + News + Synthesis + Cache | `analysis` |
| (existing trading app) | `trading` |
| audit / notifications / config | `platform` |

## Conventions
- **Tenancy stays**: every tenant table keeps `tenant_id → identity.tenants(id)` (cross-schema FK; Postgres supports it). Keep the composite `(tenant_id, deleted_at)` indexes.
- **Global vs tenant**: `knowledge.book_*` + `market.*` = no `tenant_id`; everything else tenant-scoped.
- **Soft delete** unchanged (`deleted_at`), **UUID PKs**, `TimestampMixin` — all preserved.
- **Naming**: fully-qualified `schema.table`; models set `__table_args__ = {"schema": "<name>"}`.
- **Per-schema roles/grants** for least privilege.

## Migration path (incremental, low-risk — schemas are additive)
1. `CREATE SCHEMA identity, knowledge, market, analysis, trading, platform;`
2. Add `__table_args__ = {"schema": ...}` per model (grouped by the mapping above).
3. Land the **#10 book redesign greenfield into `knowledge`** (new `book_chunks` with columns + embedding + lens).
4. Move existing tables into their schema via `ALTER TABLE public.x SET SCHEMA <name>;` (fast, metadata-only) — Alembic migration, one domain at a time.
5. Update FKs to fully-qualified targets (`identity.tenants`).
6. Grant per-schema roles; point services at qualified names.
7. Keep `db_manager` single-engine — schemas share one connection; set `search_path` or always qualify.

> Note: this touches the whole app, so sequence it behind the current book ingestion + the #10 redesign.
> `knowledge` + `market` + `analysis` (the RAG/AI stack) can migrate first; `trading`/`platform` follow.

Related: [[manthan-book-rag-testbed]] (knowledge), [[manthan-live-event-prediction]] (market+analysis), doc #12 (engines/cache).
