# D1 — Chunking / Dissection Strategy

> **The decision:** how do we divide a book into chunks *before* embedding? This is where you
> asked to put the engineering effort, and it's the single biggest driver of retrieval quality.
> **Stays pluggable** — this picks the *default*; we can run others and compare.

---

## The problem

Books are long and structured; naive fixed-size slicing destroys meaning:

- A 400-token window cuts mid-argument — half a setup in one chunk, half in the next.
- "This pattern fails 70% of the time" — *which* pattern? The referent is 3 paragraphs up.
- A retrieved fragment with no chapter/context is hard for the AI to use *or* cite.

We want each chunk to be a **self-contained meaningful unit** — one idea, one setup, one
principle — with enough context to stand alone.

---

## The options

### ★ Option A — Hybrid: structural + LLM refine *(recommended default)*

Two passes:
1. **Structural pass (cheap, deterministic):** parse the book's headings/TOC → one segment per
   chapter/section.
2. **LLM refine pass:** hand each chapter to **Claude Haiku 4.5** (book prompt-cached) and have it
   carve the chapter into **concept-units**, each with a title + one-line synopsis + concept tags.

```
Chapter 4  ──▶  unit 4.1  "Averaging down is a beginner's trap"   [risk, position-sizing]
                unit 4.2  "Sitting tight through a trend"          [patience, trend-following]
                unit 4.3  "Cutting losses fast"                    [risk, discipline]
```

**Pros:** preserves the author's structure *and* produces genuinely meaningful sub-units; every
chunk gets a synopsis for retrieval + citations; reproducible (structure is deterministic, LLM
only refines within a chapter).
**Cons:** costs a cheap LLM pass per chapter (mitigated by prompt caching → cents/book).
**Best for:** the classics — they have real chapters.

### Option B — Structural only (headings/TOC)

One chunk per heading/section; split any oversized section at paragraph boundaries.

**Pros:** ~free, instant, fully deterministic, respects author structure.
**Cons:** no synopsis; a 5,000-word section with no sub-headings becomes one giant chunk or a
crude paragraph split; quality collapses if the source has sparse/no headings (common in old OCR).
**Best for:** well-structured modern texts; a fast baseline.

### Option C — Semantic (topic-shift boundaries)

Embed each sentence; cut where consecutive-sentence similarity drops below a threshold (topic change).

**Pros:** finds real topic boundaries even with no headings; good on messy/OCR'd prose.
**Cons:** boundaries are fuzzy and threshold-sensitive; no synopsis; more compute (embed every
sentence); can split one argument or merge two.
**Best for:** poorly-structured source text where headings can't be trusted.

### Option D — LLM dissection (pure, no structure)

Send each chapter straight to Claude and let it segment end-to-end, ignoring headings.

**Pros:** the most "meaningful" division — the model decides where ideas begin and end.
**Cons:** highest LLM cost; **least reproducible** (same chapter can segment differently across
runs); throws away free structural signal.
**Best for:** prose with no usable structure at all.

---

## Side-by-side

| | A · Hybrid ★ | B · Structural | C · Semantic | D · LLM-pure |
|---|---|---|---|---|
| Meaningful units | ●●● | ●● | ●● | ●●● |
| Uses author structure | ✅ | ✅ | ❌ | ❌ |
| Synopsis per chunk | ✅ | ❌ | ❌ | ✅ |
| Reproducible | ●●● | ●●● | ●● | ● |
| Cost | Moderate | ~Free | Low | Highest |
| Handles bad/no headings | ●● | ● | ●●● | ●●● |

---

## Worked example (Option A)

Input: a ~4,000-word chapter on trading psychology (paraphrased, public-domain-style).

Output — one concept-unit:

```
unit_id:  reminiscences::ch4::u2
title:    "Sitting tight through a trend"
synopsis: "The money is made by sitting, not trading — hold a correct
           position through minor swings rather than scalping in and out."
concepts: [patience, trend-following, over-trading, conviction]
text:     <the original ~600-word passage>
chapter:  4
pages:    "51-53"
```

A query like *"should I book profits early on a winning trend trade?"* lands on this unit with high
relevance, and the AI can cite it directly.

---

## Cost (Option A, one ~300-page book)

- ~15–40 chapters × 1 Haiku call each, **book prompt-cached** so the shared text bills at cache-read
  rates → **well under \$1/book**, one-time.
- Fully re-runnable — re-dissecting a book to try different settings is cents.

## How it's built (pluggable)

```python
class ChunkingStrategy(Protocol):
    def chunk(self, doc: ParsedBook) -> list[ChunkUnit]: ...

# config: settings.book_chunking_strategy = "hybrid" | "structural" | "semantic" | "llm"
```

Every chunk row records which strategy produced it (`chunking_strategy` column), so two strategies
can coexist in the DB and be compared on the eval set (see `05-eval-harness.md`).

---

## Industry standards — where Hybrid sits

Production RAG chunking, from "everyone starts here" to "advanced but proven":

| Strategy | Popularized by | Reality check |
|---|---|---|
| Fixed-size + overlap | everyone's baseline | simple; cuts mid-idea (what we do today) |
| **Recursive splitting** | LangChain `RecursiveCharacterTextSplitter` | **the de-facto default** in production |
| **Structure-aware (headings)** | LangChain `MarkdownHeaderTextSplitter`, Unstructured.io "by_title", LlamaIndex `MarkdownNodeParser` | **best practice for structured docs & books** |
| Semantic chunking | LlamaIndex `SemanticSplitter`, LangChain `SemanticChunker` | heavily blogged, **benchmarks are mixed** — often not worth the compute |
| **Parent-document / small-to-big** | LangChain `ParentDocumentRetriever`, LlamaIndex sentence-window / auto-merging | **one of the highest-ROI patterns**; chunk small, return the parent section |
| **Contextual Retrieval** | **Anthropic (2024)** | current "advanced but proven" upgrade (our D2) |
| Agentic / LLM chunking | emerging | best quality, highest cost, least reproducible |
| Proposition / "dense" | research (*Dense X Retrieval*) | excellent recall, expensive, mostly still research |

**Norms:** chunk size 256–512 tok (precision) up to ~1024 (context); overlap 10–20%.

**The consensus recipe for books is a *stack*, not one splitter:**
1. structure-aware split on chapters/headings, then
2. recursive size-cap any oversized section, then
3. **parent-document / small-to-big retrieval** (chunk small, return the chapter), plus
4. **Contextual Retrieval** prefixes.

**Our locked design = exactly this stack:** Hybrid (D1) + Rich context prefixes (D2) +
parent-document retrieval (D3). Semantic chunking is deliberately *not* chosen — it's the
most over-hyped-relative-to-results option.

---

## Decision — D1  ✅ **LOCKED (2026-07-17): Option A — Hybrid**

- ☑ **A — Hybrid (structural + LLM refine)**  ← chosen
- ☐ B — Structural only
- ☐ C — Semantic (topic-shift)
- ☐ D — LLM dissection (pure)

**Locked rationale:** matches the industry-standard book stack (structure-aware + recursive
size-cap + contextual prefixes); preserves the author's structure and yields meaningful
concept-units. Paired with **parent-document / small-to-big retrieval** (see `03-retrieval.md`)
and **Rich enrichment** (see `02-enrichment.md`). See `DECISIONS.md` for the log.
