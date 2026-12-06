# Evaluation

> These numbers were produced with the Claude calls (gold questions, framing, judge) run through the Claude Code CLI on the same model instead of the Messages API. Retrieval and the metrics are unaffected; framing latency includes CLI start-up, so it overstates the API's latency.

Corpus: 11 books, 1,576 concept units, 892 canonical tags. Embeddings `voyage-4-large`, reranker `rerank-2.5`, LLM `claude-opus-5-5` (framing effort `low`, judge effort `low`).

Reproduce: `python -m scripts.run_eval` (framings and the goldset are cached in `data/eval/`).

## 1. Goldset retrieval

171 questions, one per sampled unit, written by the LLM without the unit's wording (`app/modules/eval/goldset.py`). The answer is that one unit, so strict recall is a lower bound: a near-duplicate unit from another book counts as a miss.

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

`tlf` latency above excludes the framing call (cached). Framing itself: p50 4.8s, p95 6.2s over 209 calls.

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

## Cost of this run

421 LLM calls, 1,472,917 input and 125,533 output tokens (cached framings and goldset not re-billed).
