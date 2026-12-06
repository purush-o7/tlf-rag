# Eval Harness — How We Measure "Meaningful"

> **Why this exists:** so every choice in D1–D4 is decided by **evidence**, not opinion. This is what
> makes "give me options and let me choose the good one" real — you choose on numbers. Build this
> **first** (it's cheap) and gate every later change through it.

---

## What we measure

A fixed **gold set** of `question → expected-unit` pairs drawn from the corpus. Example:

```
Q: "What does the book say about adding to a losing position?"
   expected: reminiscences::ch7::u3   ("averaging down is a beginner's trap")

Q: "Should I take profits early on a trend that's still working?"
   expected: reminiscences::ch4::u2   ("sitting tight through a trend")
```

Target size: **30–50 pairs** to start (enough to see real differences; cheap to grow).

## Metrics

| Metric | Meaning | Why |
|---|---|---|
| **recall@5** | is the expected unit in the top 5? | the practical "did we find it" number |
| **MRR** | 1/rank of the first correct hit | rewards ranking it high, not just present |
| **top-1 on-topic %** | is the #1 result actually relevant (judge) | catches confident-but-wrong |

## What it gates

Every knob becomes a **measured** A/B against the same gold set:

- D1: Hybrid vs Structural vs Semantic vs LLM-pure chunking
- D2: Rich vs Prefix-only vs Raw enrichment (context prefix on/off is the headline test)
- D3: Dense vs Hybrid vs Hybrid+rerank
- D4: OpenAI vs `voyage-finance-2`

Because chunks record their `chunking_strategy` and we can keep a scratch embedding column, **two
variants coexist in the DB** and run through the same harness in one command.

## How it's built

```
scripts/rag_eval.py
  --strategy hybrid --enrichment rich --retrieval dense --embedder openai
  → prints recall@5, MRR, top1% and a per-question table of hits/misses
```

Runs offline against a copy of the ingested corpus; no prod impact. Seed the gold set by having
Claude propose candidate Q→unit pairs from the ingested book, then you sanity-check them once.

## Cost

Negligible — a few dozen embeddings + retrievals per run, no LLM needed for scoring recall@5/MRR
(top-1 on-topic can use a cheap Haiku judge if you want it automated).

---

## Decision — Eval

- ☐ **Build the harness in Phase 1 and gate every change through it**  ← recommended
- ☐ Skip formal eval, decide by eyeballing results

How big a gold set to start with? ☐ 30  ☐ 50  ☐ other: ____

Who seeds the gold set? ☐ Claude proposes, you verify  ☐ you write them  ☐ other: ____
