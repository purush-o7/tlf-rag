# Implementation Plan — RAG Book Pipeline (Backend)

> Locked design → concrete build. Folder structure first (as requested), then a **phase-by-phase
> plan** with files, migrations, tests, and verification per phase. Follows CLAUDE.md conventions
> (one endpoint/file; service layer for external integrations & complex reusable algorithms; models
> in central/tenant; global response schemas). **Awaiting approval to start Phase 1.**

---

## 1. Backend folder structure (recommended)

New code is **additive** — nothing existing is deleted. `knowledge_service.py` is refactored to call
the new `rag/` + `embeddings/` layers; the current notes-RAG keeps working throughout.

```
be_manthan/
├── app/
│   ├── services/
│   │   ├── rag/                          # NEW — the book RAG pipeline (complex reusable algorithm)
│   │   │   ├── __init__.py
│   │   │   ├── pipeline.py               # orchestrates: parse → dissect → enrich → embed → store
│   │   │   ├── models.py                 # dataclasses: ParsedBook, Section, ChunkUnit, EnrichedChunk, Hit
│   │   │   ├── parsing/
│   │   │   │   ├── base.py               # BookParser protocol
│   │   │   │   ├── text_parser.py        # .txt / Project Gutenberg plain text
│   │   │   │   ├── epub_parser.py        # public-domain epub (headings/TOC)
│   │   │   │   └── pdf_parser.py         # reuse existing pypdf loader
│   │   │   ├── chunking/
│   │   │   │   ├── base.py               # ChunkingStrategy protocol
│   │   │   │   ├── structural.py         # headings/TOC
│   │   │   │   ├── semantic.py           # topic-shift (optional)
│   │   │   │   ├── llm_dissection.py     # pure LLM (optional)
│   │   │   │   ├── hybrid.py             # ★ DEFAULT (structural + LLM refine)
│   │   │   │   └── registry.py           # resolve strategy by config name
│   │   │   ├── enrichment/
│   │   │   │   ├── base.py               # EnrichmentStrategy protocol
│   │   │   │   ├── rich.py               # ★ DEFAULT (context prefix + synopsis + concepts)
│   │   │   │   ├── context_prefix.py     # prefix only
│   │   │   │   ├── raw.py                # raw (today's behaviour)
│   │   │   │   └── registry.py
│   │   │   ├── retrieval/
│   │   │   │   ├── base.py               # RetrievalStrategy protocol
│   │   │   │   ├── dense.py              # ★ DEFAULT scoring (pgvector cosine + floor)
│   │   │   │   ├── parent_document.py    # ★ small-to-big expansion (cross-cutting, Phase 3)
│   │   │   │   ├── hybrid.py             # dense + BM25 (Phase 5)
│   │   │   │   ├── reranked.py           # + reranker (Phase 5)
│   │   │   │   └── registry.py
│   │   │   └── eval/
│   │   │       ├── harness.py            # recall@5, MRR, top-1-on-topic
│   │   │       └── goldset.py            # load / seed gold Q→unit pairs
│   │   ├── embeddings/                   # NEW — dedicated embedding-pipeline service layer
│   │   │   ├── __init__.py
│   │   │   ├── service.py                # EmbeddingService: registry, batching, dims, retries, re-embed jobs
│   │   │   ├── base.py                   # EmbeddingProvider protocol
│   │   │   └── providers/
│   │   │       ├── openai.py             # text-embedding-3-small (kept)
│   │   │       └── voyage.py             # voyage-4-large (default) + voyage-finance-2 (A/B)
│   │   ├── config_service.py            # NEW — ConfigService: decrypt-and-serve, cache, env fallback
│   │   └── knowledge_service.py         # existing — refactored to delegate to rag/ + embeddings/
│   ├── core/
│   │   └── settings.py                  # existing — only bootstrap secrets remain (ENCRYPTION_KEY, DB, redis)
│   ├── utils/
│   │   └── crypto.py                    # existing — REUSED as-is (Fernet/MultiFernet); no change
│   ├── models/
│   │   ├── central/
│   │   │   └── app_config.py            # NEW — encrypted app config (key/value_enc/is_secret)
│   │   └── tenant/
│   │       └── knowledge.py             # existing — extended (title, synopsis, concepts, chapter, …)
│   ├── routers/
│   │   ├── admin_config/                # NEW — superadmin config CRUD
│   │   │   ├── api.py
│   │   │   ├── list.py                  # GET /admin/config (secrets masked)
│   │   │   └── update.py                # PUT /admin/config/{key}
│   │   └── knowledge/                   # existing — book upload/reprocess reuse
│   │       └── upload_book.py           # NEW endpoint (or extend upload.py) for book ingest
│   ├── workers/
│   │   └── tasks.py                     # existing — add ingest_book actor (calls rag.pipeline)
│   └── migration/versions/             # NEW alembic revisions (schema additions)
├── scripts/
│   └── rag_eval.py                     # CLI: run the eval harness across strategy/provider combos
└── tests/
    ├── test_config_service.py          # NEW
    ├── test_embeddings_service.py      # NEW
    ├── test_rag_chunking.py            # NEW
    ├── test_rag_pipeline.py            # NEW
    └── test_rag_retrieval.py           # NEW
```

**Why this shape:** each stage (`chunking/`, `enrichment/`, `retrieval/`) is a package with a
`base.py` protocol + a file per strategy + a `registry.py` — that's the pluggability we locked in. The
`embeddings/` service layer is separate so providers never leak into RAG code. `config_service.py` is
the single decrypt-and-serve authority, built on the existing `crypto.py`.

---

## 2. Phase-by-phase plan

Each phase is independently shippable, tested, and deployed. I stop for your review between phases.

### Phase 1 — Foundations: Config/Secrets + Embedding service layer
**Goal:** DB-backed encrypted config, and a multi-provider embedding service — the substrate
everything else needs.

- **Models/migration:** `app_config` (central); `knowledge_documents`/`knowledge_chunks` additive
  columns (per `06-data-model.md`). One Alembic migration.
- **Services:** `config_service.py` (ConfigService — loads config, decrypts via `crypto.py`, caches
  with Redis-pub/sub invalidation, env fallback); `embeddings/` service layer with `openai` +
  `voyage` providers (keys sourced from ConfigService). Default embedding model = `voyage-4-large`.
- **Endpoints:** `admin_config/` (GET masked list, PUT a key — superadmin, audited).
- **Frontend (separate FE task):** an Admin → Settings/Integrations page to edit keys.
- **Tests:** `test_config_service.py`, `test_embeddings_service.py` (fake providers).
- **Verify:** set a provider key via the admin endpoint, confirm ConfigService serves it decrypted;
  embed a string through both providers behind the service.
- **Deploy:** backend `--migrate`. No behaviour change to existing flows (env fallback).

### Phase 2 — Book ingestion pipeline
**Goal:** ingest the first public-domain book end-to-end into the store.

- **Services:** `rag/parsing/*`, `rag/chunking/*` (Hybrid default), `rag/enrichment/*` (Rich default),
  `rag/pipeline.py`. Uses Claude Haiku (book prompt-cached) for dissection + enrichment.
- **Worker:** `ingest_book` Dramatiq actor → `rag.pipeline`.
- **Endpoint:** book upload (`knowledge/upload_book.py`) → stages file → enqueues actor.
- **Tests:** `test_rag_chunking.py`, `test_rag_pipeline.py` (fake LLM + fake embedder).
- **Verify:** ingest the chosen book on a dev/prod run; inspect the produced concept-units +
  synopses + prefixes; confirm rows land with all metadata.
- **Deploy:** backend. First real book in the store.

### Phase 3 — Retrieval (small-to-big) + eval harness
**Goal:** high-quality retrieval + the measurement rig that gates everything after.

- **Services:** `rag/retrieval/dense.py` + `rag/retrieval/parent_document.py` (small-to-big);
  `rag/eval/harness.py` + `goldset.py`.
- **Script:** `scripts/rag_eval.py` (recall@5 / MRR / top-1) across strategy+provider combos.
- **Wire-in:** the agent's `search_knowledge` tool returns book hits (unit match → parent section),
  era-tagged, gated by the relevance floor.
- **Tests:** `test_rag_retrieval.py`.
- **Verify:** seed a 30–50 pair gold set (Claude proposes, you approve); baseline the metrics.
- **Deploy:** backend.

### Phase 4 — Embedding A/B → lock the default
**Goal:** confirm `voyage-4-large` vs `voyage-finance-2` vs OpenAI on our corpus.

- Re-embed the corpus sample per provider (scratch column), run `rag_eval.py`, compare metrics.
- Lock the winning default in config; log the result in `DECISIONS.md`.
- **Your input:** confirm the eval numbers → I set the default.

### Phase 5 — Retrieval upgrades + analyst wiring
**Goal:** precision at scale + the product payoff.

- Add `hybrid.py` (dense + BM25) and `reranked.py` (Voyage/Cohere) if the eval shows top-k precision
  is the bottleneck.
- Wire retrieved **principles** into the analyst verdict as gated, skeptical supporting rationale
  (era-framed), per the three-layer thesis.
- **Verify:** eval delta + an analyst-flow smoke test.

---

## 3. Open items to confirm before/within phases

- **First book** (Phase 2 blocker) — which public-domain title.
- **Chunk approval** — approve chunks before publish, or auto-publish? *(I'll default to "approve".)*
- **Config move-list & scope** (Phase 1) — confirm the key list + central-only vs per-tenant (`07`).

None block **Phase 1** (foundations) — it needs no book and no approval-UX decision.

---

## 4. Guardrails carried through

- CLAUDE.md conventions (global schemas, one endpoint/file, tenant isolation, soft delete).
- Master `ENCRYPTION_KEY` stays in env; only config *values* move to the DB (`07-config-secrets.md`).
- Everything pluggable + eval-gated; no silent provider lock-in.
- Each phase: tests green + deployed + verified before the next.

---

## 5. Approval

**Proposed start: Phase 1 (Config/Secrets + Embedding service layer)** — it's the foundation, needs no
outstanding decision, and changes no existing behaviour. On your approval I begin Phase 1 and check
back in before Phase 2.
