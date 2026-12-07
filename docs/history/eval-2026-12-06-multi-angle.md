# Evaluation

> These numbers were produced with the Claude calls (question writing, framing, answers, judges) run through the Claude Code CLI on the same model instead of the Messages API. Retrieval and the metrics are unaffected; framing latency includes CLI start-up, so it overstates the API's latency.

Corpus: 11 books, 1,576 concept units, 892 canonical tags. Embeddings `voyage-4-large`, reranker `rerank-2.5`, LLM `claude-opus-5-5` (framing effort `low`, judge effort `low`, answer effort `medium`).

Reproduce: `python -m scripts.run_eval --multifacet`. Questions, framings, grades, answers and judgments are cached in `data/eval/`, so a re-run only re-scores.

## 1. Multi-facet questions: retrieval

60 questions, each one plain message a trader might send ("…how should I think about this?"), built from three passages in different lenses so that a full analysis needs all three angles (`app/modules/eval/multifacet.py`). Every method gets the same single question; TLF frames it into lenses itself, the baselines retrieve on it once. Browse every question, ranking and grade in [eval_viewer.html](eval_viewer.html).

Angles by lens: risk 29, price-action 24, trend-framework 23, behavioral-bias 20, trader-psychology 19, india-context 18, crowd-psychology 17, news-reaction 13, options 11, macro-intermarket 6.

### How it is scored

**The answer key.** The top 10 of every variant and every framing run are pooled per question (3,909 passages in all, about 65 per question). Claude reads each pooled passage in full (the same text an answer would see) and grades it 0/1/2 twice over:

- **overall**: how useful it is for analysing the situation as a whole, including aspects outside the three angles (2 = an analyst would cite it, 1 = partly useful);
- **per angle**: whether it teaches the idea that angle needs, through any example or wording.

Passages outside the pool count as 0. Overall grades in the pool: 798 graded 0, 1,943 graded 1, 1,168 graded 2.

**Can the grades be trusted?** 200 pooled passages (seeds excluded) were graded a second time in fresh batches. Overall grade: 77% identical, 100% within one, weighted kappa 0.73. Angle grades: 87% identical, kappa 0.81 (above 0.6 is usually read as substantial agreement, above 0.8 as near-perfect).

**The metrics** (all over the top 10):

- **nDCG@10**: are these the most relevant passages, best first? Overall grades, gain 2^g − 1 (a 2 is worth three 1s), each rank discounted by log2(rank + 1), divided by the best possible top 10 from the pool.
- **α-nDCG@10** (α = 0.5): relevance plus spread across the three angles. Angle grades; an angle's gain halves each time a higher passage already touched it, so ten passages on one angle score below passages that span all three.
- **angles covered**: share of the three angles with a passage graded 2 for it; **all 3**: share of questions with all three; **first-hit RR**: mean over the angles of 1 / rank of the angle's first grade-2 passage.
- **P@10 ≥ 1** and **P@10 = 2**: share of the top 10 graded at least 1, and exactly 2, overall.

TLF variants are the mean over 3 framing runs (framing is an LLM call and varies); the spread columns give the lowest and highest run. 95% intervals bootstrap the questions.

### Results

| variant | nDCG@10 | 95% CI | spread | α-nDCG@10 | 95% CI | spread | angles covered | all 3 | first-hit RR | P@10 ≥ 1 | P@10 = 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.223 | 0.194–0.253 | – | 0.327 | 0.283–0.372 | – | 0.178 | 0.017 | 0.059 | 0.472 | 0.077 |
| dense | 0.590 | 0.552–0.627 | – | 0.650 | 0.612–0.692 | – | 0.578 | 0.183 | 0.253 | 0.892 | 0.407 |
| hybrid | 0.451 | 0.419–0.486 | – | 0.547 | 0.510–0.583 | – | 0.483 | 0.100 | 0.184 | 0.758 | 0.267 |
| dense + rerank | 0.675 | 0.635–0.713 | – | 0.684 | 0.639–0.724 | – | 0.667 | 0.367 | 0.352 | 0.915 | 0.485 |
| hybrid + rerank | 0.624 | 0.589–0.660 | – | 0.669 | 0.625–0.711 | – | 0.594 | 0.217 | 0.333 | 0.855 | 0.420 |
| tlf | 0.584 | 0.547–0.621 | 0.571–0.595 | 0.599 | 0.560–0.639 | 0.583–0.614 | 0.593 | 0.178 | 0.265 | 0.861 | 0.410 |
| tlf (no tag enrichment) | 0.600 | 0.565–0.635 | 0.597–0.603 | 0.634 | 0.597–0.669 | 0.627–0.639 | 0.609 | 0.194 | 0.284 | 0.869 | 0.414 |
| tlf + rerank | 0.686 | 0.642–0.726 | 0.681–0.690 | 0.662 | 0.621–0.702 | 0.660–0.664 | 0.706 | 0.372 | 0.343 | 0.909 | 0.511 |
| tlf, top 3 lenses | 0.573 | 0.535–0.611 | 0.556–0.586 | 0.594 | 0.554–0.631 | 0.581–0.610 | 0.565 | 0.139 | 0.263 | 0.841 | 0.402 |
| tlf, top 4 lenses | 0.579 | 0.538–0.619 | 0.579–0.581 | 0.591 | 0.550–0.632 | 0.579–0.613 | 0.572 | 0.128 | 0.268 | 0.854 | 0.402 |
| tlf, lenses weighted 2+ | 0.583 | 0.545–0.619 | 0.569–0.593 | 0.598 | 0.558–0.637 | 0.582–0.614 | 0.587 | 0.178 | 0.264 | 0.860 | 0.408 |
| tlf + query lane | 0.612 | 0.578–0.646 | 0.609–0.617 | 0.651 | 0.612–0.688 | 0.647–0.656 | 0.613 | 0.250 | 0.281 | 0.897 | 0.433 |
| tlf-tags | 0.699 | 0.668–0.730 | 0.687–0.710 | 0.682 | 0.647–0.714 | 0.682–0.683 | 0.657 | 0.322 | 0.322 | 0.960 | 0.520 |
| tlf-tags, no tag lane | 0.688 | 0.659–0.718 | 0.685–0.690 | 0.674 | 0.640–0.708 | 0.668–0.678 | 0.650 | 0.300 | 0.308 | 0.968 | 0.507 |
| tlf-tags + rerank | 0.724 | 0.685–0.761 | 0.717–0.732 | 0.697 | 0.657–0.735 | 0.694–0.698 | 0.700 | 0.356 | 0.358 | 0.952 | 0.550 |

Paired differences (same questions; bootstrap of the per-question differences, so an interval that excludes 0 is a real difference at this sample size):

| comparison | nDCG diff [95% CI] | α-nDCG diff [95% CI] | angles covered diff [95% CI] |
|---|---|---|---|
| tlf vs dense | -0.006 [-0.053, +0.039] | -0.051 [-0.101, -0.006] | +0.015 [-0.054, +0.085] |
| tlf vs hybrid + rerank | -0.041 [-0.081, +0.001] | -0.070 [-0.119, -0.021] | -0.002 [-0.067, +0.065] |
| tlf + rerank vs hybrid + rerank | +0.061 [+0.031, +0.090] | -0.008 [-0.039, +0.021] | +0.111 [+0.044, +0.178] |
| tlf-tags + rerank vs hybrid + rerank | +0.100 [+0.067, +0.134] | +0.028 [-0.002, +0.057] | +0.106 [+0.041, +0.170] |
| tlf-tags + rerank vs tlf + rerank | +0.038 [+0.010, +0.069] | +0.035 [+0.002, +0.069] | -0.006 [-0.061, +0.048] |
| tlf + rerank vs dense + rerank | +0.011 [-0.025, +0.046] | -0.022 [-0.059, +0.010] | +0.039 [-0.022, +0.100] |
| tlf-tags + rerank vs dense + rerank | +0.049 [+0.015, +0.085] | +0.013 [-0.012, +0.041] | +0.033 [-0.024, +0.087] |
| tlf-tags vs tlf | +0.116 [+0.085, +0.145] | +0.083 [+0.046, +0.122] | +0.065 [+0.009, +0.119] |
| tlf-tags vs tlf-tags, no tag lane | +0.011 [-0.004, +0.027] | +0.008 [-0.011, +0.026] | +0.007 [-0.022, +0.037] |
| tlf (no tag enrichment) vs tlf | +0.016 [-0.001, +0.033] | +0.034 [+0.016, +0.052] | +0.017 [-0.019, +0.054] |

Blind framings averaged 7.3 lenses (max 10); the lens sets of two runs of the same question overlap 0.94 (Jaccard).

`tlf-tags` variants use the tag-aware framing: Claude reads the knowledge map (every tag in each lens with its passage count) and writes search questions per lens in the corpus's vocabulary. It chose 6.8 lenses on average (lens-set overlap across runs 0.89), 1.5 questions and 4.4 tags per lens; 0.0% of the tags it named were not in the map. It flagged 2.6 angles per question as not in the books, most often: fii/dii flow data, defence sector fundamentals, rbi policy specifics, buyback price floor mechanics, fpi/dii flow data analysis, smallcap valuation metrics, ipo allotment mechanics and listing-day statistics, battery-tech sector fundamentals.

## 2. Multi-facet questions: answers (earlier run)

Each method's top 8 fed the `/ask` prompt; a judge scored each answer's coverage of the three angles (0/1/2 each), groundedness and depth (0-5), and a blind judge picked the better of two answers in both orders. Not re-run with the new grading.

| variant | coverage | 95% CI | grounded | depth |
|---|---|---|---|---|
| dense | 0.567 | 0.522–0.611 | 4.25 | 3.03 |
| hybrid + rerank | 0.575 | 0.533–0.617 | 4.23 | 3.07 |
| tlf | 0.539 | 0.497–0.583 | 4.32 | 2.92 |
| tlf + rerank | 0.594 | 0.550–0.636 | 4.30 | 3.00 |
| tlf-tags + rerank | 0.558 | 0.522–0.600 | 4.25 | 3.00 |

| blind preference | score | 95% CI | won both | lost both | split or tie |
|---|---|---|---|---|---|
| tlf vs hybrid + rerank | 0.367 | 0.267–0.475 | 15 | 31 | 14 |
| tlf + rerank vs hybrid + rerank | 0.517 | 0.408–0.617 | 22 | 20 | 18 |
| tlf vs dense | 0.483 | 0.383–0.583 | 18 | 20 | 22 |
| tlf-tags + rerank vs hybrid + rerank | 0.525 | 0.417–0.642 | 26 | 23 | 11 |
| tlf-tags + rerank vs tlf + rerank | 0.550 | 0.442–0.658 | 26 | 20 | 14 |

## 3. Scenarios (LLM judge)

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

## 4. Single-unit lookup (goldset)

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
