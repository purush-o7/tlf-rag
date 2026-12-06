# D3 — Retrieval at Query Time

> **The decision:** given a query, how do we find the best chunks? **Stays pluggable.**
> Today: pure dense (pgvector cosine) + the relevance floor we already shipped.

---

## The problem

Dense embedding search is great at *meaning* ("book profits early on a winner" ≈ "sitting through a
trend") but weak at *exact terms* — a specific indicator name, a ticker, an author's coined phrase.
Keyword search is the opposite. On a growing book corpus you want both, then a precision pass on top.

---

## Cross-cutting: parent-document / small-to-big  ✅ **LOCKED-IN**

Independent of A/B/C below, we adopt the **small-to-big** pattern (a top industry-standard,
LangChain `ParentDocumentRetriever` / LlamaIndex auto-merging): **match on the small concept-unit**
(sharp, precise) but **return the surrounding section/chapter** to the AI so it has full context.

```
query ──▶ match concept-unit (precise)  ──▶ expand to parent section ──▶ hand full context to AI
          e.g. "sitting through a trend"     the whole ch.4 passage
```

This is orthogonal to the dense-vs-hybrid-vs-rerank choice — it changes *what we return*, not *how
we score*. It's cheap (a parent-id lookup) and high-ROI, so it's in from Phase 1. The data model
already supports it: each chunk carries `chapter`/`page_range` and a parent reference.

---

## The options *(how we score candidates)*

### Option A — Dense only *(current)*

pgvector cosine over the embeddings + the `knowledge_min_score` floor (already live).

**Pros:** simplest; already built and verified. **Cons:** misses exact-term matches; on a large
corpus the top-k can include near-duplicates or tangents.
**Verdict:** keep for **Phase 1** — good enough while the corpus is small.

### Option B — Hybrid: dense + keyword (BM25)

Run embedding search *and* Postgres full-text (`tsvector`/`ts_rank`, i.e. BM25-style) in parallel,
then fuse the two ranked lists (Reciprocal Rank Fusion).

**Pros:** catches exact terms embeddings blur (indicator names, tickers, quoted phrases); no external
dependency — all in Postgres. **Cons:** two indexes to maintain; fusion weighting needs a little
tuning.
**Verdict:** the natural **Phase 2** step; big precision gain for modest effort.

### ★ Option C — Hybrid + reranker *(target)*

Hybrid retrieves ~20–30 candidates → a **reranker** (Voyage `rerank-2` or Cohere Rerank) scores each
candidate against the query → keep the top 5.

**Pros:** best precision by a clear margin — the reranker reads query+chunk together, catching
relevance that bi-encoder embeddings miss. **Cons:** an external rerank API call per query (small
latency + cost); one more provider.
**Verdict:** add once the corpus is big enough that top-k precision matters — **Phase 2/3**.

---

## Side-by-side

| | A · Dense | B · Hybrid | C · Hybrid+rerank ★ |
|---|---|---|---|
| Semantic match | ●●● | ●●● | ●●● |
| Exact-term match | ● | ●●● | ●●● |
| Top-k precision | ●● | ●●● | ●●●● |
| Latency | Lowest | Low | +1 API hop |
| External dependency | none | none | reranker API |
| Effort | done | small | small–moderate |

---

## Recommended path

**Phase 1: keep Dense** (already shipped). **Phase 2: add Hybrid**, measure on the eval set.
**Phase 2/3: add the reranker** if the eval set shows top-k precision is the bottleneck. Each step
is measured, not assumed.

## How it's built (pluggable)

```python
class RetrievalStrategy(Protocol):
    async def search(self, tenant_id, query: str, *, k: int) -> list[Hit]: ...

# config: settings.book_retrieval_strategy = "dense" | "hybrid" | "reranked"
```

Same `Hit` shape out of every strategy, so the agent tool and API don't change when we swap.

---

## Decision — D3

**✅ LOCKED-IN (2026-07-17): parent-document / small-to-big** retrieval (returns the parent section
around a matched unit) — adopted from Phase 1, orthogonal to the scoring choice below.

**Scoring method — phased (default in bold):**

- ☑ **A→ then B/C — Dense now, add Hybrid + rerank in Phase 2**  ← chosen
- ☐ B — Go Hybrid (dense + BM25) now
- ☐ C — Go Hybrid + reranker now
- ☐ Dense only, no rerank ever

**Rationale:** small-to-big gives the biggest context-quality win up front and is cheap; the
dense→hybrid→rerank scoring ladder is added as the corpus grows and the eval set shows precision is
the bottleneck. See `DECISIONS.md`.
