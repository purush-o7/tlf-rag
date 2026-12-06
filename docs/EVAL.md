# Evaluation

> These numbers were produced with the Claude calls (question writing, framing, answers, judges) run through the Claude Code CLI on the same model instead of the Messages API. Retrieval and the metrics are unaffected; framing latency includes CLI start-up, so it overstates the API's latency.

Corpus: 11 books, 1,576 concept units, 892 canonical tags. Embeddings `voyage-4-large`, reranker `rerank-2.5`, LLM `claude-opus-5-5` (framing effort `low`, judge effort `low`, answer effort `medium`).

Reproduce: `python -m scripts.run_eval --multifacet`. Questions, framings, grades, answers and judgments are cached in `data/eval/`, so a re-run only re-scores.

## 1. Multi-facet questions: answers

60 questions, each one plain message a trader might send ("…what does this mean?"), built from three passages in different lenses so that a full answer needs all three angles (`app/modules/eval/multifacet.py`). Every method gets the same single question; TLF frames it into lenses itself, the baselines retrieve on it once. Each method's top 8 feed the same answer prompt as `/ask`.

Facets by lens: risk 29, price-action 24, trend-framework 23, behavioral-bias 20, trader-psychology 19, india-context 18, crowd-psychology 17, news-reaction 13, options 11, macro-intermarket 6.

**Judged answers.** Coverage is the share of the question's facets the answer covers (judge gives 0/1/2 per facet); all facets is the share of answers covering every facet fully; grounded and depth are 0-5.

| variant | coverage | 95% CI | all facets | grounded | depth |
|---|---|---|---|---|---|
| dense | 0.567 | 0.522–0.611 | 0.017 | 4.25 | 3.03 |
| hybrid + rerank | 0.575 | 0.533–0.617 | 0.017 | 4.23 | 3.07 |
| tlf | 0.539 | 0.497–0.583 | 0.000 | 4.32 | 2.92 |
| tlf + rerank | 0.594 | 0.550–0.636 | 0.017 | 4.30 | 3.00 |
| tlf-tags + rerank | 0.558 | 0.522–0.600 | 0.000 | 4.25 | 3.00 |

Paired difference in coverage (same questions, bootstrap):

| comparison | mean diff | 95% CI | P(first better) |
|---|---|---|---|
| tlf vs dense | -0.028 | -0.075 to +0.022 | 0.13 |
| tlf vs hybrid + rerank | -0.036 | -0.078 to +0.006 | 0.04 |
| tlf + rerank vs hybrid + rerank | +0.019 | -0.022 to +0.061 | 0.83 |
| tlf-tags + rerank vs hybrid + rerank | -0.017 | -0.056 to +0.025 | 0.26 |
| tlf-tags + rerank vs tlf + rerank | -0.036 | -0.072 to +0.003 | 0.04 |

**Blind preference.** The judge sees the question and two answers labelled A and B, with no method names, and picks the better analysis. Each pair is judged in both orders; a question scores 1 if the first method wins both, 0 if it loses both, else in between.

| pair | score | 95% CI | won both | lost both | split or tie |
|---|---|---|---|---|---|
| tlf vs hybrid + rerank | 0.367 | 0.267–0.475 | 15 | 31 | 14 |
| tlf + rerank vs hybrid + rerank | 0.517 | 0.408–0.617 | 22 | 20 | 18 |
| tlf vs dense | 0.483 | 0.383–0.583 | 18 | 20 | 22 |
| tlf-tags + rerank vs hybrid + rerank | 0.525 | 0.417–0.642 | 26 | 23 | 11 |
| tlf-tags + rerank vs tlf + rerank | 0.550 | 0.442–0.658 | 26 | 20 | 14 |

## 2. Multi-facet questions: retrieval coverage

The top 10 of every variant (and every framing run) were pooled per question and the judge graded each pooled unit 0/1/2 against each facet, so the answer key is not any one method's idea of similarity.

- **α-nDCG@10** (α = 0.5): graded gain, discounted by rank, where a facet's gain halves each time a higher result already covered it, so ten results on one angle score below results that span all three.
- **facet recall**: share of facets with a fully relevant unit in the top 10; **all facets**: share of questions with all three; **facet RR**: mean 1/rank of each facet's first fully relevant unit.
- **precision**: share of the top 10 relevant to some facet; **redundancy**: share of the relevant ones that add no facet not already covered above them.

TLF variants are the mean over 3 framing runs (framing is an LLM call and varies); the spread column gives the lowest and highest run. Framings averaged 7.3 lenses (max 10); the lens sets of two runs of the same question overlap 0.94 (Jaccard).

`tlf-tags` variants use the tag-aware framing: Claude reads the knowledge map (every tag in each lens with its passage count) and writes search questions per lens in the corpus's vocabulary. It chose 6.8 lenses on average (lens-set overlap across runs 0.89), 1.5 questions and 4.4 tags per lens; 0.0% of the tags it named were not in the map and were dropped. It flagged 2.6 angles per question as not covered, e.g. fii/dii flow data, defence sector fundamentals, rbi policy specifics, buyback price floor mechanics, fpi/dii flow data analysis, smallcap valuation metrics, ipo allotment mechanics and listing-day statistics, battery-tech sector fundamentals.

| variant | α-nDCG@10 | 95% CI | run spread | facet recall | all facets | facet RR | precision | redundancy |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.313 | 0.275–0.352 | – | 0.150 | 0.017 | 0.059 | 0.422 | 0.435 |
| dense | 0.568 | 0.530–0.609 | – | 0.461 | 0.083 | 0.183 | 0.808 | 0.703 |
| hybrid | 0.513 | 0.474–0.550 | – | 0.417 | 0.067 | 0.168 | 0.658 | 0.618 |
| dense + rerank | 0.664 | 0.626–0.702 | – | 0.617 | 0.267 | 0.334 | 0.855 | 0.738 |
| hybrid + rerank | 0.647 | 0.605–0.686 | – | 0.517 | 0.117 | 0.313 | 0.782 | 0.708 |
| tlf | 0.570 | 0.535–0.606 | 0.563–0.584 | 0.569 | 0.133 | 0.237 | 0.795 | 0.693 |
| tlf (no tag enrichment) | 0.600 | 0.566–0.634 | 0.582–0.611 | 0.600 | 0.172 | 0.262 | 0.803 | 0.707 |
| tlf + rerank | 0.655 | 0.615–0.692 | 0.650–0.658 | 0.661 | 0.322 | 0.344 | 0.823 | 0.697 |
| tlf, top 3 lenses | 0.575 | 0.534–0.613 | 0.572–0.579 | 0.554 | 0.128 | 0.250 | 0.771 | 0.700 |
| tlf, top 4 lenses | 0.565 | 0.525–0.603 | 0.553–0.582 | 0.550 | 0.122 | 0.244 | 0.770 | 0.699 |
| tlf, lenses weighted 2+ | 0.568 | 0.534–0.604 | 0.560–0.584 | 0.563 | 0.133 | 0.236 | 0.793 | 0.693 |
| tlf + query lane | 0.592 | 0.558–0.628 | 0.589–0.595 | 0.533 | 0.167 | 0.230 | 0.818 | 0.704 |
| tlf-tags | 0.659 | 0.628–0.690 | 0.657–0.662 | 0.631 | 0.244 | 0.293 | 0.904 | 0.763 |
| tlf-tags, no tag lane | 0.650 | 0.615–0.685 | 0.640–0.657 | 0.630 | 0.261 | 0.278 | 0.901 | 0.768 |
| tlf-tags + rerank | 0.683 | 0.649–0.718 | 0.674–0.698 | 0.644 | 0.289 | 0.339 | 0.886 | 0.728 |

Paired differences (same questions, bootstrap):

| comparison | α-nDCG diff | 95% CI | P(first better) | facet recall diff | 95% CI |
|---|---|---|---|---|---|
| tlf vs dense | +0.002 | -0.050 to +0.052 | 0.54 | +0.107 | +0.041 to +0.176 |
| tlf vs hybrid + rerank | -0.077 | -0.122 to -0.031 | 0.00 | +0.052 | -0.007 to +0.117 |
| tlf + rerank vs hybrid + rerank | +0.008 | -0.020 to +0.038 | 0.70 | +0.144 | +0.074 to +0.220 |
| tlf-tags + rerank vs hybrid + rerank | +0.036 | +0.005 to +0.066 | 0.99 | +0.128 | +0.063 to +0.200 |
| tlf-tags + rerank vs tlf + rerank | +0.028 | -0.003 to +0.059 | 0.96 | -0.017 | -0.063 to +0.030 |
| tlf + rerank vs dense + rerank | -0.009 | -0.045 to +0.025 | 0.33 | +0.044 | -0.013 to +0.106 |
| tlf-tags + rerank vs dense + rerank | +0.019 | -0.007 to +0.046 | 0.92 | +0.028 | -0.024 to +0.081 |
| tlf-tags vs tlf | +0.089 | +0.052 to +0.127 | 1.00 | +0.063 | +0.009 to +0.115 |
| tlf-tags vs tlf-tags, no tag lane | +0.010 | -0.010 to +0.029 | 0.84 | +0.002 | -0.031 to +0.035 |
| tlf (no tag enrichment) vs tlf | +0.030 | +0.007 to +0.052 | 0.99 | +0.031 | -0.006 to +0.067 |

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

The first multi-facet run made 1,269 LLM calls (6.27M input and 0.76M output tokens): 60 question writes, 180 blind framings, the pooled grading, 240 answers, 240 answer judgments and 360 pairwise judgments. Adding the tag-aware variants took 604 more calls (3.52M input, 0.40M output): 180 tag-aware framings, grading for newly pooled passages, 60 answers, 60 judgments and 240 pairwise judgments. Every stage is cached in `data/eval/multifacet/`, so re-scoring (as for this report) needs no LLM calls, only Voyage.
