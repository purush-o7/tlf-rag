# RAG Book Ingestion — Decision Log

Chronological record of locked decisions, so the "why" travels with the code.
Each entry: what was decided, when, and the rationale. Open items live in the README.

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

## Still open

- **D4 final default** — eval-confirm `voyage-4-large` vs `voyage-finance-2` vs OpenAI on our corpus (default set; A/B pending).
- **Config/secrets storage** — encrypted config (incl. embedding provider keys) in DB under one env master key, one class to decrypt, updatable from the frontend. *Checking existing encryption first, then plan.* → `07-config-secrets.md`
- **Chunk approval** — approve chunks before publish, or auto-publish?
- **First book(s)** — which public-domain title(s) to start with.

## Locked design summary (Phase 1)

**Hybrid chunking → Rich contextual enrichment → OpenAI embeddings → pgvector store →
small-to-big dense retrieval**, all behind pluggable strategy interfaces, gated by an eval harness
(`05-eval-harness.md`). Additive schema in `06-data-model.md`.
