# Evaluation

> **Superseded.** This run used an older prompt that told the model it was searching trading books, even in the "no map" versions. The current result, with a generic prompt and 130 new situations, is in the [README](../README.md#results).

> These numbers were produced with the Claude calls (question writing, search questions, grading) run through the Claude Code CLI on the same model instead of the Messages API. Retrieval and the metrics are unaffected; framing latency includes CLI start-up, so it overstates the API's latency.

Corpus: 11 books, 1,576 concept units, 892 canonical tags. Embeddings `voyage-4-large`, reranker `rerank-2.5`, LLM `claude-opus-5-5` (framing effort `low`, judge effort `low`, answer effort `medium`).

Reproduce: `python -m scripts.run_eval --multifacet`. Questions, search questions, framings and grades are cached in `data/eval/`, so a re-run only re-scores.

## 1. Context retrieval (multi-facet questions)

60 questions, each one plain message a trader might send ("…how should I think about this?"), built so that thinking it through needs several pieces of context from different parts of the books (`app/modules/eval/multifacet.py`). Every method gets the same single question. Browse every question, ranking and grade in [eval_viewer.html](eval_viewer.html).

**The method** (`map` mode): Claude reads a topic map (subjects per lens with passage counts, a coarse layer over the fine tags) and writes 3-5 search questions; each runs through dense search; lists merge by rank fusion; reranked against the original question.

### How it is scored

**The answer key.** The top 10 of every variant and every run are pooled per question, together with passages graded in earlier runs (4,432 passages in all, about 74 per question). Claude reads each passage in full and grades how useful it is for thinking the situation through: 2 = an analyst would cite it, 1 = partly useful, 0 = not useful. Passages outside the pool count as 0. Grades in the pool: 876 graded 0, 2,270 graded 1, 1,286 graded 2.

**Can the grades be trusted?** 200 pooled passages were graded a second time in fresh batches: 77% identical, 100% within one, weighted kappa 0.73 (above 0.6 is usually read as substantial agreement).

**The two metrics** (over the top 10):

- **nDCG@10**: are the most useful passages at the top? Gain 2^g − 1 (a 2 is worth three 1s), each rank discounted by log2(rank + 1), divided by the best possible top 10 from the pool.
- **useful in top 10**: the share of the top 10 graded at least 1.

Map variants are the mean over 3 runs of question writing (an LLM call that varies); the spread column gives the lowest and highest run. 95% intervals bootstrap the questions.

### Results

| variant | nDCG@10 | 95% CI | spread | useful in top 10 | 95% CI |
|---|---|---|---|---|---|
| dense + rerank | 0.674 | 0.634–0.712 | – | 0.915 | 0.885–0.942 |
| hybrid + rerank | 0.624 | 0.588–0.659 | – | 0.855 | 0.813–0.893 |
| no-map questions + dense + rerank | 0.737 | 0.699–0.772 | 0.736–0.738 | 0.952 | 0.929–0.972 |
| tag map + dense + rerank | 0.725 | 0.687–0.762 | 0.724–0.727 | 0.951 | 0.926–0.972 |
| topic map + dense + rerank | 0.712 | 0.673–0.749 | 0.699–0.722 | 0.944 | 0.923–0.964 |

Paired differences (same questions; bootstrap of the per-question differences, so an interval that excludes 0 is a real difference at this sample size):

| comparison | nDCG@10 diff [95% CI] | useful in top 10 diff [95% CI] |
|---|---|---|
| topic map + dense + rerank vs no-map questions + dense + rerank | -0.025 [-0.051, +0.001] | -0.008 [-0.023, +0.008] |
| topic map + dense + rerank vs tag map + dense + rerank | -0.013 [-0.033, +0.008] | -0.006 [-0.022, +0.009] |
| topic map + dense + rerank vs dense + rerank | +0.038 [+0.012, +0.064] | +0.029 [+0.006, +0.054] |
| no-map questions + dense + rerank vs dense + rerank | +0.063 [+0.035, +0.091] | +0.037 [+0.018, +0.058] |
| tag map + dense + rerank vs no-map questions + dense + rerank | -0.012 [-0.033, +0.010] | -0.002 [-0.022, +0.019] |

**Decision rule, fixed before the run:** the method must beat no-map questions + dense + rerank on nDCG@10 with a paired interval that excludes 0. **Does not pass.** topic map + dense + rerank vs no-map questions + dense + rerank on nDCG@10: -0.025 [-0.051, +0.001]; the interval includes 0.

With the topic map, Claude wrote 5.0 questions per situation, 3.9 terms per question; 0.0% of the terms it named were not in the map. It flagged 3.8 things per situation as not in the books, most often: indian smallcap circuit limits and surveillance measures, nse sme platform rules (lot sizes, circuit limits, surveillance measures), exchange surveillance measures (asm/gsm), sme ipo platform rules and listing norms, grey market premium, indian defence sector fundamentals, forensic accounting of related-party round-tripping, green-hydrogen technology and economics.

## 2. Scenarios (LLM judge)

38 plain-language market situations (`app/modules/eval/scenarios.py`). The judge scores each retrieved set (top 12) 0-5. The scenarios were written for a 44-book corpus with chart, candlestick, options and futures books, so low scores on those axes mostly measure what the open corpus lacks.

| variant | mean relevance | 95% CI |
|---|---|---|
| dense | 2.13 | 1.74–2.50 |
| hybrid | 2.08 | 1.74–2.42 |
| tlf | 2.32 | 1.97–2.66 |
| hybrid + rerank | 2.47 | 2.11–2.84 |
| tlf + rerank | 2.29 | 1.95–2.63 |

### Mean relevance by axis

| axis | n | dense | hybrid | tlf | hybrid + rerank | tlf + rerank |
|---|---|---|---|---|---|---|
| adversarial | 3 | 2.33 | 2.33 | 2.67 | 3.33 | 3.00 |
| candlestick | 3 | 1.67 | 2.00 | 2.00 | 2.33 | 2.33 |
| commodities | 2 | 2.50 | 2.50 | 2.00 | 2.50 | 2.50 |
| equity | 7 | 2.86 | 2.86 | 3.14 | 3.29 | 3.14 |
| forex | 2 | 1.50 | 1.00 | 1.50 | 1.50 | 1.50 |
| futures | 4 | 0.50 | 0.50 | 0.75 | 1.00 | 0.75 |
| index-india | 5 | 1.80 | 1.60 | 2.00 | 2.00 | 1.80 |
| options | 5 | 2.00 | 2.00 | 2.20 | 1.80 | 1.80 |
| price-action | 3 | 1.67 | 2.00 | 1.67 | 2.00 | 1.67 |
| psychology | 4 | 3.75 | 3.25 | 4.00 | 4.25 | 3.75 |

### Gaps under `hybrid + rerank`

Corpus gaps (the concept is not in the books): cost of carry (3), measured move (2), volume confirmation (2), implied volatility (2), roll yield (2), india market structure (2), risk-off (2), head and shoulders (1), triple top (1), neckline (1), neckline break (1), failed retest (1), momentum divergence (1), ascending triangle (1), measured target (1), continuation pattern (1), cup and handle (1), rounded bottom (1), handle pullback (1), pivot point (1), rising wedge (1), momentum exhaustion (1), volume divergence (1), reversal risk (1), earnings gap (1).

Retrieval gaps (in the books, not surfaced): basis (2), smart money (1), false breakout (1), bearish divergence (1), dead-cat bounce (1), loss aversion (1), indecision (1), bull trap (1), stop loss (1), covered call (1), opportunity cost (1), fair value (1), overtrading (1), sector rotation (1), tulipomania (1), short squeeze (1), hubris (1), greater fool (1), order flow (1).

## 3. Single-unit lookup (goldset)

171 questions, one per sampled unit, written by the LLM without the unit's wording (`app/modules/eval/goldset.py`). The answer is that one unit, so strict recall is a lower bound: a near-duplicate unit from another book counts as a miss. This tests finding one passage from a paraphrase of it, where a single dense query is at its best; it is not the task TLF is built for.

| variant | R@1 | R@5 | R@10 | MRR@10 | MRR 95% CI | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.456 | 0.708 | 0.784 | 0.570 | 0.506–0.634 | 0.622 | 1 | 1 |
| dense | 0.842 | 0.982 | 0.994 | 0.905 | 0.867–0.938 | 0.927 | 0 | 0 |
| hybrid | 0.673 | 0.883 | 0.959 | 0.773 | 0.722–0.823 | 0.818 | 1 | 1 |
| tlf (no tag enrichment) | 0.363 | 0.608 | 0.702 | 0.467 | 0.403–0.530 | 0.523 | 1 | 3 |
| tlf | 0.287 | 0.526 | 0.637 | 0.395 | 0.331–0.457 | 0.453 | 1 | 1 |
| dense + rerank | 0.942 | 1.000 | 1.000 | 0.971 | 0.950–0.988 | 0.978 | 558 | 1599 |
| hybrid + rerank | 0.942 | 1.000 | 1.000 | 0.971 | 0.950–0.988 | 0.978 | 577 | 1229 |
| tlf + rerank | 0.702 | 0.737 | 0.737 | 0.719 | 0.649–0.787 | 0.724 | 536 | 721 |

### MRR@10 by book

| book | bm25 | dense | hybrid | tlf (no tag enrichment) | tlf | dense + rerank | hybrid + rerank | tlf + rerank |
|---|---|---|---|---|---|---|---|---|
| hamilton-1922-stock-market-barometer | 0.545 | 0.896 | 0.728 | 0.466 | 0.408 | 0.972 | 0.972 | 0.861 |
| lebon-1895-the-crowd | 0.594 | 0.967 | 0.867 | 0.498 | 0.407 | 0.967 | 0.967 | 0.767 |
| lefevre-1923-reminiscences-of-a-stock-operator | 0.474 | 0.764 | 0.694 | 0.594 | 0.525 | 0.938 | 0.938 | 0.792 |
| mackay-1841-extraordinary-popular-delusions | 0.590 | 0.939 | 0.791 | 0.291 | 0.161 | 0.977 | 0.977 | 0.516 |
| nelson-1903-abc-of-stock-speculation | 0.348 | 0.861 | 0.659 | 0.326 | 0.440 | 1.000 | 1.000 | 0.706 |
| nse-2024-fo-rationalisation-circular | 1.000 | 1.000 | 1.000 | 0.750 | 0.750 | 1.000 | 1.000 | 1.000 |
| nse-nifty-banknifty-option-strategies | 0.700 | 0.800 | 0.840 | 1.000 | 0.900 | 1.000 | 1.000 | 1.000 |
| sebi-2024-index-derivatives-circular-mirror | 1.000 | 1.000 | 1.000 | 0.840 | 0.800 | 1.000 | 1.000 | 1.000 |
| sebi-securities-market-booklet | 0.767 | 0.900 | 0.900 | 0.617 | 0.750 | 1.000 | 1.000 | 1.000 |
| selden-1912-psychology-of-the-stock-market | 0.917 | 1.000 | 1.000 | 0.694 | 0.486 | 1.000 | 1.000 | 1.000 |
| wyckoff-1910-studies-in-tape-reading | 0.384 | 0.950 | 0.600 | 0.762 | 0.700 | 0.900 | 0.900 | 0.900 |

## Cost

LLM usage of each run that made calls (cached stages are never re-billed, so a re-score costs nothing but Voyage):

| date | what ran | calls | input tokens | output tokens |
|---|---|---|---|---|
| 2026-12-06 | gold set + scenarios (first eval) | 421 | 1,472,917 | 125,533 |
| 2026-12-06 | multi-facet: questions, blind framings, grading, answers, judges | 1,269 | 6,270,430 | 760,077 |
| 2026-12-06 | tag-aware framings, grading, answers, judges | 604 | 3,519,559 | 398,268 |
| 2026-12-06 | full-text re-grade with overall relevance + grader check | 477 | 3,780,543 | 176,139 |
| 2026-12-07 | map-guided search: 5 variants, 3 runs | 432 | 2,369,874 | 173,335 |
| 2026-12-07 | no-map questions + dense + rerank | 31 | 94,277 | 2,839 |
| 2026-12-07 | topic map (174 topics) vs tag map vs no map, dense | 202 | 773,111 | 98,053 |
