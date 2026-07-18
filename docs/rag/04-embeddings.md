# D4 — Embedding Model

> **The decision:** which model turns text into vectors? **Stays pluggable** (we already resolve the
> embedder via a provider interface). My strong advice: **decide this one with data, not upfront.**

---

## First, a correction

You mentioned "OpenAI or something Claude promotes." Important: **Anthropic has no first-party
embeddings API.** What Anthropic actually recommends is **Voyage AI**. So the real choice is
OpenAI vs Voyage — and Voyage has a **finance-domain model** that's directly on-point for a trading
corpus.

---

## The options

### Option A — OpenAI `text-embedding-3-small` *(today)*

- **Dim:** 1536. General-purpose, cheap, already wired end-to-end.
- **Pros:** zero migration, proven on our stack, fine baseline quality.
- **Cons:** general model — blurs domain distinctions (a *call option* vs a *covered call* are
  closer in its space than they should be for trading text).

### ★ Option B — Voyage `voyage-4-large` *(newest general — chosen default)*

- **Dim:** 1024 default (also 256 / 512 / 2048, Matryoshka). Series-4, Voyage's current best.
- **Pros:** newest generation; Voyage calls it "best general-purpose & multilingual retrieval
  quality"; **flexible dims + quantization** (float/int8/uint8/binary/ubinary → 4–32× storage
  savings in pgvector); **$0.12/1M with 200M free tokens** (~1,000 books free); 32K context.
- **Cons:** general (not finance-specialised); switching from OpenAI is a dim migration + re-embed.

### Option C — Voyage `voyage-finance-2` *(finance-domain)*

- **Dim:** 1024 only; float only (no quantization); Series-**2** (two generations older).
- **Pros:** explicitly finance-tuned; $0.12/1M with 50M free tokens.
- **Cons:** old architecture — a 2-gen-newer general model (voyage-4-large) typically matches or
  beats an old domain model even on-domain; no dim/quantization flexibility.

---

## Latest pricing & specs (fetched 2026-07-17, Voyage docs)

| | OpenAI 3-small | **voyage-4-large ★** | voyage-finance-2 |
|---|---|---|---|
| Price / 1M tok | ~$0.02 | **$0.12** | $0.12 |
| Free tokens | — | **200M (~1,000 books)** | 50M (~250 books) |
| Generation | — | **Series 4 (newest)** | Series 2 (old) |
| Dims | 1536 | **256/512/1024/2048** | 1024 only |
| Quantization | float | **float/int8/uint8/binary/ubinary** | float only |
| Context | 8K | 32K | 32K |
| Domain fit (finance) | ●● | ●●● (general, newest) | ●●●● (tuned, but old) |
| Est. cost / ~300-pg book | ~0.4¢ | ~2.4¢ | ~2.4¢ |

*(Reference, same 200M free tier: `voyage-4` $0.06, `voyage-4-lite` $0.02.)*

**Cost is a rounding error (~2¢/book) — decide on quality.** voyage-4-large is the same price as
finance-2, has 4× the free tier, is 2 generations newer, and adds dim + quantization flexibility;
finance-2's only edge is domain tuning on an old architecture. The eval harness confirms the winner
on *our* corpus.

---

## Recommendation: **default `voyage-4-large`; A/B the rest**

Cost is negligible, so pick on quality and generation:

1. **Build-first default: `voyage-4-large`** (newest, same price as finance-2, 200M free, dim +
   quantization flexibility).
2. Build the **eval harness** (`05-eval-harness.md`) and **A/B** voyage-4-large vs `voyage-finance-2`
   vs OpenAI (incumbent baseline) on our book corpus — recall@5, MRR, top-1-on-topic.
3. The eval **confirms** the default; prior is voyage-4-large wins or ties. finance-2 only overtakes
   if domain tuning beats a 2-gen-newer model on *our* text.

The dedicated embedding-service layer (below) runs all three as a config loop — no extra work.

## How it's built (already pluggable)

We already have `EmbeddingProvider` (`app/services/ai/providers/`) resolved by
`settings.embedding_provider`. Adding Voyage = a new provider class + a dimensioned migration; the
call sites don't change. To A/B without disrupting prod, the scratch table carries a second
`embedding_voyage Vector(1024)` column so both can be queried against the same eval set.

---

## Architecture — a dedicated embedding-pipeline service layer *(required)*

Direction from the product owner: **do not bolt provider logic into the RAG code.** Build a
**standalone service layer that owns the entire embedding/model pipeline** — provider selection,
API config/keys, batching, dimension handling, retries/rate-limits, and the re-embed / migration
jobs. RAG ingestion and retrieval call *this* layer; they never talk to OpenAI or Voyage directly.

```
RAG ingestion / retrieval
        │  (embed_texts / embed_query — provider-agnostic)
        ▼
┌───────────────────────────────────────────────┐
│  EmbeddingService  (dedicated layer)           │
│  • provider registry: openai | voyage | …      │
│  • per-provider config, keys, dims, batch caps │
│  • retries, rate-limit handling, backoff       │
│  • re-embed / migration jobs (dim changes)     │
└───────────────────────────────────────────────┘
        │                         │
   OpenAIEmbeddingProvider   VoyageEmbeddingProvider
   (text-embedding-3-small)  (voyage-4-large default,
                              voyage-finance-2 for A/B)
```

**Both providers stay first-class.** OpenAI is *kept*, not deprecated — the layer is multi-provider
and config-selectable, so switching (or A/B-ing) is a config change, not a rewrite, and OpenAI never
"suffers." We already have an `EmbeddingProvider` interface + `get_embedder()`; this promotes it into
a proper service that also owns batching, dims, and the migration/re-embed jobs. A second dimensioned
vector column lets both providers be queried against the same eval set without disrupting prod.

---

## Decision — D4  ✅ **DEFAULT SET (2026-07-17): `voyage-4-large`; keep OpenAI; dedicated service layer**

- ☑ **Build-first default: `voyage-4-large`** — newest generation, same price as finance-2, 200M free
  tokens, dim + quantization flexibility
- ☑ **Keep OpenAI `text-embedding-3-small`** as a first-class supported provider (incumbent baseline)
- ☑ **Keep `voyage-finance-2` in the A/B** — in case domain tuning still wins on our corpus
- ☑ **Dedicated embedding-pipeline service layer** (multi-provider, swappable) — see above
- ☐ Final default confirmed by the eval harness (prior: voyage-4-large wins or ties)

**Status:** default set to **voyage-4-large**; OpenAI + finance-2 stay live for the eval A/B, which
confirms the final default. See `DECISIONS.md`.
