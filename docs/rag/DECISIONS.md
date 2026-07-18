# RAG Book Ingestion — Decision Log

Chronological record of locked decisions, so the "why" travels with the code.
Each entry: what was decided, when, and the rationale. Open items live in the README.

---

### 2026-07-18 — Phase 5a SHIPPED ✅ (hybrid retrieval: contextual BM25 + dense + RRF)

Completes Anthropic's Contextual Retrieval recipe — Phase 2 built the contextual *embeddings*, 5a
adds the contextual *BM25* half and fuses the two. Deployed (migration `c4d5e6f7a8b9`).

- **In-Postgres BM25, no new infra:** a generated `book_chunks.tsv` (`to_tsvector` over
  `context_prefix + content` — the same enriched text we embed) + GIN index. Generated ⇒ no
  ingest-pipeline change; existing rows indexed on migrate.
- **New retrievers, same `Hit` shape / small-to-big:** `SparseRetriever` (`websearch_to_tsquery`
  + `ts_rank_cd`; gibberish ⇒ empty tsquery ⇒ nothing, floor-for-free) and `HybridRetriever`
  (dense + sparse each to `book_hybrid_candidate_k=20`, fused by RRF `Σ1/(60+rank)`).
- **Selected via config, default stays `dense`:** `book_retrieval_strategy` now accepts
  `hybrid`/`bm25`; the flip to `hybrid` waits on an eval win on a real book (Phase 5c). No change to
  the agent, `search_books`, or the tenant-BYOK path. Full suite 194 passed.

**Next — Phase 5b:** Voyage `rerank-2.5` two-stage reranker (reuses the tenant Voyage key);
**5c:** eval A/B `dense`/`hybrid`/`reranked` on the first real book, then flip the default. See
`09-phase-5-hybrid-rerank.md`.

### 2026-07-18 — Phase 5b SHIPPED ✅ (cross-encoder rerank: Voyage rerank-2.5)

Code-only (no migration). Deployed; 196 passed.

- **Two-stage retrieval:** `RerankedRetriever` pulls a wider candidate set from a **hybrid** stage-1
  (fanned out to ≥ the rerank pool), then `VoyageReranker` re-scores each (query, unit) pair via
  Voyage `rerank-2.5` and returns top-k. `Hit.score` becomes the reranker's relevance score.
- **Strict BYOK, no new secret:** the reranker resolves `voyage_api_key` per tenant through
  `ConfigService` — the *same* key as embeddings.
- **Graceful:** no key or an API error keeps the stage-1 order (best-effort), never fails the query.
- **Config-selected, default still `dense`:** `book_retrieval_strategy="reranked"` + knobs
  `book_rerank_model="rerank-2.5"`, `book_rerank_candidate_k=20`. Flip waits on the 5c eval.

**Next — Phase 5c:** strategy-override in the eval harness → A/B `dense`/`hybrid`/`reranked` on the
first real book → flip the default via config on a measured win.

---

### 2026-07-17 — D1 Chunking → **Hybrid (structural + LLM refine)** ✅ LOCKED

Split by chapter/heading (deterministic), then Claude Haiku (book prompt-cached) carves each
chapter into concept-units with title + synopsis + concepts.

**Why:** matches the industry-standard book stack (structure-aware + recursive size-cap +
contextual prefixes); preserves author structure *and* yields meaningful units; reproducible.
Semantic chunking rejected as over-hyped-relative-to-results. Details: `01-chunking.md`.

---

### 2026-07-17 — D2 Enrichment → **Rich (context prefix + synopsis + concepts)** ✅ LOCKED

Embed a Claude-written context prefix (Anthropic Contextual Retrieval) prepended to each chunk;
store synopsis, concept tags, source, era, chapter, page as metadata.

**Why:** the context prefix is the single highest-leverage retrieval improvement on chunked books;
synopsis/concepts power citations + filtering; the `era` tag lets the AI frame old advice. Generated
in the same cheap prompt-cached Haiku pass as the D1 refine. Details: `02-enrichment.md`.

---

### 2026-07-17 — D3 Retrieval → **parent-document / small-to-big** (Phase 1) ✅ LOCKED

Match on the small concept-unit for precision, return the surrounding section/chapter for context.
Orthogonal to the scoring method.

**Why:** a top industry-standard pattern (`ParentDocumentRetriever` / auto-merging); biggest
context-quality win, very cheap. The scoring ladder (Dense → Hybrid+BM25 → +reranker) stays phased,
added as the corpus grows and the eval set shows precision is the bottleneck. Details: `03-retrieval.md`.

---

### 2026-07-17 — D4 Embeddings → **default `voyage-4-large`, keep OpenAI + finance-2 in A/B, dedicated service layer** ✅ DEFAULT SET

Build-first default is **`voyage-4-large`** (Voyage's newest general model). OpenAI
`text-embedding-3-small` stays a first-class provider (incumbent baseline); `voyage-finance-2` stays
in the eval A/B. All behind a **dedicated embedding-pipeline service layer** (provider registry,
config/keys, batching, dims, retries, re-embed/migration jobs); RAG code never calls a provider directly.

**Why the switch from finance-2 to voyage-4-large:** latest Voyage data (fetched 2026-07-17) —
voyage-4-large is **the same price ($0.12/1M)**, has **4× the free tier (200M vs 50M)**, is **two
generations newer** (series 4 vs series 2), and adds **Matryoshka dims + quantization** (int8/binary →
big pgvector storage savings). finance-2's only edge is domain tuning on an old architecture, which a
2-gen-newer general model typically matches or beats. Cost is a rounding error (~2¢/book) so quality
decides; the eval harness confirms the final default. Details: `04-embeddings.md`.

---

### 2026-07-18 — Phase 1 SHIPPED ✅ (Config/Secrets + Embedding service layer)

Deployed to prod (migration `f1a2b3c4d5e6`, `app_config` table live). No behaviour change to
existing flows (env fallback throughout).

- **Config/secrets:** `app_config` central table; `ConfigService` (single decrypt-and-serve authority,
  built on existing `crypto.py`, TTL cache + env fallback); admin `GET/PUT /admin/config` (superadmin,
  secrets masked, audited). Master `ENCRYPTION_KEY` stays in env.
- **Embedding service layer:** `app/services/embeddings/` — provider protocol + OpenAI (1536) and
  Voyage (voyage-4-large 1024 default, voyage-finance-2 for A/B) providers, keys from ConfigService;
  `EmbeddingService` owns provider selection, batching, dims, document/query input_type.
- 20 new tests; full suite 171 passed (lone failure is the pre-existing WS-route harness quirk).

**Next:** Phase 2 (book ingestion) — needs the first public-domain book chosen. Also pending: set the
real OpenAI/Voyage keys via `/admin/config` (or they keep working from env until then).

---

### 2026-07-18 — Phase 2 SHIPPED ✅ (Book ingestion pipeline)

Deployed to prod (migration `a2b3c4d5e6f7`; `book_documents`/`book_sections`/`book_chunks` live).

- **Corpus:** shared **central** book tables (public-domain educational texts), separate from the
  per-tenant notes KB; `book_chunks.embedding` is `Vector(1024)` (voyage-4-large) with an HNSW cosine
  index; sections carry the parent text for small-to-big (Phase 3).
- **Pipeline** (`app/services/rag/`): parse (chapter-aware) → **Hybrid** chunk (structural split +
  one LLM refine call/section for title/synopsis/concepts, **verbatim content preserved**, graceful
  on LLM failure) → **Rich** enrich (deterministic Contextual-Retrieval prefix) → embed via the
  Phase-1 embedding service (voyage) → store. Idempotent re-process; strategy/provider from the DB
  config store; LLM + embedder injectable.
- **Surface:** `ingest_book` worker actor; books router (upload/list/get/delete, superadmin
  `books.manage`); `book_service` persistence + file staging.
- 24 new tests; full suite 185 passed (lone failure is the pre-existing WS-route harness quirk).

**To run a real ingest:** set `voyage_api_key` via `PUT /admin/config`, then `POST /api/books`
(multipart: file + title + author + published_year). Pipeline runs in the worker.

**Next:** Phase 3 (retrieval — small-to-big + eval harness), then wire book knowledge into the agent.

---

### 2026-07-18 — Phase 3 SHIPPED ✅ (Retrieval + eval harness + agent wire-in)

Deployed to prod (no migration — services/endpoint/agent only).

- **Retrieval** (`app/services/rag/retrieval/`): dense pgvector cosine over book concept-units,
  expanded to the parent section (**small-to-big**) with citation + era, gated by the relevance
  floor; `search_books()` + `POST /books/search` (superadmin). Strategy/provider config-driven.
- **Eval harness** (`app/services/rag/eval/` + `scripts/rag_eval.py`): gold-set load/save + optional
  LLM propose; recall@k / MRR / top-1-on-topic — the rig that gates every D1–D4 A/B.
- **Agent wire-in:** the trading agent's knowledge search now also surfaces **era-tagged book
  principles** (matched unit + parent context), fenced + floored — reasoning material, not signals.
  Best-effort: no Voyage key / empty corpus yields nothing, never breaks the turn.
- 4 new tests; full suite 189 passed (lone failure is the pre-existing WS-route quirk).

**Phases 1–3 shipped.** Remaining: Phase 4 (embedding A/B → lock default on real books) and Phase 5
(hybrid+rerank if the eval calls for it; wire principles into the analyst verdict). Both need a real
book ingested first → set `voyage_api_key` + `POST /books`, then seed a gold set (`rag_eval.py propose`).

---

### 2026-07-18 — D4 FINALIZED → `voyage-4-large` only, **no A/B** ✅ (owner call)

Owner: "we don't need the A/B — go with the single Voyage one (voyage-4-large) for now." So the
embedding model is **locked to voyage-4-large**; the finance-2/OpenAI eval A/B (former Phase 4) is
**dropped**. The embedding service stays multi-provider (both remain config-selectable), but we run
single-provider. The eval harness is repurposed to validate **retrieval + chunking quality on real
books**, not to pick the embedding model.

**Hybrid chunking — proceed with care.** Keep Hybrid (D1) as the default but treat it as unproven
until we run a real book through it: watch for verbatim-content drift, over/under-splitting, and
refine-pass quality. We validate by trying it, not by assuming.

---

### 2026-07-18 — BYOK Pass A SHIPPED ✅ (tenant-scoped config + account UI + tenant-keyed embeddings)

Owner: provider keys must be **tenant-specific, admin-set, in the account UI**. Decided:
**strict BYOK** (a tenant's AI is off until its admin sets keys — no platform fallback) and **books
stay central** (platform-ingested once; each tenant queries with its own Voyage key — same
voyage-4-large model → compatible vectors). Deployed (migration `b3c4d5e6f7a8`).

- **Config store tenant-scoped:** `app_config.tenant_id` (NULL=platform/global, set=tenant),
  partial-unique per scope; `ConfigService.get(key, tenant_id)` strict for tenants, global keeps env
  fallback (platform config + central book ingestion). New `integrations.manage` permission → `admin`
  role (migration + seed), so tenant admins (not just superadmin) manage keys.
- **Account API + UI:** `GET/PUT /account/integrations` (tenant admin; anthropic/voyage/openai;
  masked, audited) + **Account → Integrations** frontend page.
- **Embeddings keyed per tenant:** providers + `EmbeddingService` + `search_books` take `tenant_id`;
  the agent embeds book queries with its tenant's Voyage key; book *ingestion* uses the platform key.
- Full suite 192 passed + FE build clean.

**Pass B (next):** wire the agent's **Claude** to the tenant's `anthropic_api_key` (strict) — the
sensitive core-AI-path change. (Notes-KB OpenAI embedding also still on the global key — fold into B.)

### 2026-07-18 — BYOK Pass B SHIPPED ✅ (Claude + notes-KB embeddings per tenant, strict)

Code-only (no migration — reuses Pass A's tenant-scoped config). Deployed; 192 passed.

- **Tenant Claude:** new `get_tenant_llm(tenant_id)` in `ai/registry.py` resolves the tenant's
  `anthropic_api_key` (strict — raises `AppException(ai_key_unconfigured, 503)` with an
  "add it in Account → Integrations" message when unset), wraps in the same failover breaker.
  `get_llm()` kept as the **platform** provider (book dissection + eval propose only).
- **Wired to tenant Claude:** the AI agent (`_turn.make_agent` now async), `ai/chat`,
  conversations send/stream, backtest `chat_stream`, and `analyst_service.extract_calls` /
  `verify_and_rank` (both now take `tenant_id`; the 3 worker call sites in `jobs.py` pass `tid`).
- **Notes-KB embeddings per tenant:** `knowledge_service.embed_texts(..., tenant_id)` routes through
  the tenant's OpenAI key; `create`/`upload`/`reprocess` pre-check `tenant_embeddings_configured`
  → 503 "add it in Account → Integrations" when unset (replaces the old env-based `embeddings_configured`).
- **Net effect:** every tenant-facing AI path (chat, backtest chat, analyst, notes-KB) is now strict
  BYOK — off until that tenant's admin sets its key. Only central book *ingestion* and eval still use
  the platform key.

---

## Still open

- **Try it out** — set `voyage_api_key` (`PUT /admin/config`), ingest the first public-domain book
  (`POST /books`), seed a gold set (`scripts/rag_eval.py propose`), and **validate Hybrid chunking +
  retrieval quality** on real content.
- **Chunk approval** — approve chunks before publish, or auto-publish? (currently auto)
- **First book(s)** — which public-domain title(s) to start with.
- **Phase 5 (later)** — hybrid+rerank retrieval *if* the eval shows top-k precision is the bottleneck;
  wire retrieved principles into the analyst verdict.

*(Dropped: the embedding A/B — D4 finalized to voyage-4-large only.)*

## Locked design summary (Phase 1)

**Hybrid chunking → Rich contextual enrichment → OpenAI embeddings → pgvector store →
small-to-big dense retrieval**, all behind pluggable strategy interfaces, gated by an eval harness
(`05-eval-harness.md`). Additive schema in `06-data-model.md`.
