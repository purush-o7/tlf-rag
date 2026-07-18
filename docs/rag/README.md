# RAG Book Ingestion — Design Docs

> **How to use this folder.** One doc per decision. Read them at your own pace, in order.
> Each ends with a **Decision** block you fill in whenever you like — no need to answer live.
> Nothing is built yet; we implement each stage once you've marked its decision.

We already have a working RAG spine (pgvector + HNSW cosine + a relevance-score floor, verified
on prod). This project upgrades **ingestion and retrieval quality for long-form books** and wires
the knowledge into the AI's analyst-verification flow.

---

## The thesis — a three-layer edge

| Layer | Source | Answers | Cadence |
|---|---|---|---|
| **Principles** | Public-domain trading/finance books | "What does classic wisdom say about *this kind of setup*?" | Ingested once |
| **Signal** | Analyst calls (paste/upload) | "What's called *today*, and does live data back it?" | Daily |
| **Ground truth** | Our algorithms | LTP / SMA / RSI / %chg — the skeptical verifier | Real-time |

**The rule:** book knowledge is **reasoning material, not a trade signal.** It makes the analyst
*verdict* wiser; it never becomes a buy/sell trigger on its own. Books contradict each other and
age badly.

**Corpus:** public-domain, educational — the classics (*Reminiscences of a Stock Operator*, early
Wyckoff/Gann-era texts). A stated goal is to **test how well century-old wisdom still holds**, so
every chunk is tagged with **source + era** and the AI frames it accordingly ("this is 1923 advice").

---

## Core engineering principle: everything is pluggable

The most important call isn't *which* strategy — it's that each stage is a **swappable strategy
behind one interface**, chosen by config. That means you can run the **same book through two
strategies and compare on an eval set** — choosing with evidence, not vibes — and change your mind
later with a config flag + re-ingest, not a rewrite.

```
ChunkingStrategy   ─ Structural | Semantic | LLMDissection | Hybrid
EnrichmentStrategy ─ Raw | ContextPrefix | Rich
RetrievalStrategy  ─ Dense | Hybrid | Reranked
EmbeddingProvider  ─ OpenAI | Voyage
```

---

## The pipeline

```
book ──▶ [1 PARSE] ──▶ [2 DISSECT] ──▶ [3 ENRICH] ──▶ [4 EMBED] ──▶ [5 STORE] ──▶ [6 RETRIEVE]
        extract text    divide into     add context/    vectors      pgvector +    query-time
        + structure     meaningful      synopsis/tags                 metadata      strategy
                        units
```

Stages 2, 3, 6, and the embedding choice are the four decisions below.

---

## The decisions (one doc each)

| # | Decision | Doc | My default |
|---|---|---|---|
| D1 | How to **dissect** a book into chunks | [`01-chunking.md`](01-chunking.md) | Hybrid (structural + LLM refine) |
| D2 | What to **store & embed** per chunk | [`02-enrichment.md`](02-enrichment.md) | Rich (prefix + synopsis + concepts) |
| D3 | How **retrieval** works at query time | [`03-retrieval.md`](03-retrieval.md) | Dense now → Hybrid+rerank later |
| D4 | Which **embedding model** | [`04-embeddings.md`](04-embeddings.md) | OpenAI now, A/B Voyage later |
| — | How we **measure** "meaningful" | [`05-eval-harness.md`](05-eval-harness.md) | Build first, gate every change |

**Supporting:**
- [`06-data-model.md`](06-data-model.md) — the additive schema changes.
- [`07-config-secrets.md`](07-config-secrets.md) — DB-backed, encrypted, frontend-updatable config/keys (reuses existing `crypto.py`).
- [`08-implementation-plan.md`](08-implementation-plan.md) — **the build plan: backend folder structure + phase-by-phase delivery.**

---

## Phased build plan

1. **Phase 1** — D1 Hybrid + D2 Rich on current OpenAI embeddings + the eval harness. Biggest
   quality jump, no migration.
2. **Phase 2** — D3 Hybrid + reranker.
3. **Phase 3** — D4 A/B Voyage; migrate only if it wins.
4. **Phase 4** — wire retrieved principles into the analyst verdict (gated, skeptical).

Each phase is independently shippable and reversible.

---

## Master decision sheet

Locked decisions are logged in [`DECISIONS.md`](DECISIONS.md).

- **D1 Chunking:** ✅ **LOCKED → Hybrid** (structural + LLM refine)
- **D2 Enrichment:** ✅ **LOCKED → Rich** (context prefix + synopsis + concepts)
- **D3 Retrieval:** ✅ **LOCKED → parent-document / small-to-big** in Phase 1; scoring ladder Dense → Hybrid+rerank phased
- **D4 Embeddings:** ✅ **DEFAULT → `voyage-4-large`** (newest, same price as finance-2, 200M free, quantization); keep OpenAI + finance-2 in the eval A/B; dedicated multi-provider service layer
- **Approve chunks before publish?** ☐ approve ☐ auto-publish  *(open)*
- **First book(s):** ____________________  *(open)*
