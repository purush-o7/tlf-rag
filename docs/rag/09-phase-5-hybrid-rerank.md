# Phase 5 — Hybrid retrieval + Reranking

> Completes Anthropic's Contextual Retrieval recipe. Phase 2 built **contextual embeddings**
> (the `context_prefix` embedded with each unit); Phase 5 adds the **contextual BM25** half plus a
> reranker. Everything slots behind the existing `Retriever` strategy interface (`03-retrieval.md`)
> and is gated by the eval harness (`05-eval-harness.md`) — we only flip the default when the
> numbers on a real book improve.

## Why (fit for the book corpus)

Pure dense retrieval misses **exact terminology** that trading books lean on — `RSI(14)`,
"cup and handle", "stop-loss", indicator/author names. Keyword (BM25) catches those; dense catches
paraphrase/meaning. Merging both (RRF) is the industry-standard production retriever. A cross-encoder
**reranker** then re-scores the merged candidates for precision. Both reuse infrastructure we already
have — the reranker uses the **tenant's existing Voyage BYOK key**, no new provider/secret.

## Design principles

- **Additive & pluggable.** New retrievers register under `book_retrieval_strategy`
  (`dense` stays the default until eval says otherwise). No change to the agent, the `search_books`
  entry point, or the `Hit` shape.
- **In-Postgres, no new infra.** BM25 via native Postgres full-text search (`tsvector` + GIN),
  not a new extension or search service. Same DB, same deploy.
- **Contextual BM25.** The FTS document is `context_prefix + content` — the *same* enriched text we
  embed — so the keyword index inherits the contextual blurb, exactly per Anthropic.
- **Strict BYOK preserved.** Reranking resolves the Voyage key via `ConfigService` per tenant, same
  as embeddings; graceful fallback to the base ordering if the key/API is unavailable.
- **Eval-gated.** Default stays `dense`. The eval script compares `dense` vs `hybrid` vs `reranked`
  on the gold set; we flip `book_retrieval_strategy` (config, no deploy) only on a measured win.

## Sub-phases (each independently shippable, each with tests)

### 5a — Hybrid (BM25 + dense + RRF)
- **Migration:** add a generated `tsvector` column `tsv` to `book_chunks`
  (`to_tsvector('english', coalesce(context_prefix,'') || ' ' || content)`, STORED) + GIN index.
  Generated ⇒ **zero ingest-pipeline change**; existing rows get indexed on migrate.
- `SparseRetriever` — `websearch_to_tsquery` + `ts_rank_cd`, same join to section/doc → `Hit`.
  Gibberish queries produce an empty tsquery ⇒ nothing returned (off-topic floor for free).
- `HybridRetriever` — runs dense + sparse each to `book_hybrid_candidate_k`, merges by
  **Reciprocal Rank Fusion** (`Σ 1/(rrf_k + rank)`), returns top-k. Reuses both leg retrievers.
- Register `"hybrid"`; settings `book_rrf_k=60`, `book_hybrid_candidate_k=20`.

### 5b — Reranker (Voyage `rerank-2.5`)
- `VoyageReranker` — POST `/v1/rerank` with the enriched candidate texts; tenant Voyage key via
  `ConfigService`; returns reordered indices + scores. Graceful fallback → base order on error.
- `RerankedRetriever` — decorator: pulls `book_rerank_candidate_k` from a base retriever
  (default `hybrid`), reranks down to k.
- Register `"reranked"`; settings `book_rerank_provider="voyage"`, `book_rerank_model="rerank-2.5"`,
  `book_rerank_candidate_k=20`.

### 5c — Eval comparison + flip
- Add a `strategy`/`k` override path so the eval harness can A/B `dense`/`hybrid`/`reranked` in one
  run without mutating global config.
- Ingest the first real book, run the comparison, and **flip `book_retrieval_strategy` via config**
  if hybrid/reranked wins. Log the numbers in `DECISIONS.md`.

## Not in Phase 5 (deliberately deferred)

- RAG-Fusion (multi-query) — cheap recall bump; revisit if eval shows recall is the bottleneck.
- RAPTOR (hierarchical summaries) — suits books, but `synopsis`/`concepts` enrichment already covers
  part of it; revisit only if "whole-chapter / big-picture" queries fail eval.
- CRAG / Self-RAG / Adaptive routing / GraphRAG / Vision — wrong fit for a curated, timeless,
  text-only principles corpus, and they pull in a LangGraph-style stack we don't run.
