# Live event-driven, narrative & sentiment-aware retrieval + prediction (FUTURE WORK)

Status: **future work — documented, not yet built.** Come back to this after the book-corpus RAG
(schema redesign + v2 retrieval) and the gap-filling resources are in.

## The thesis

Markets are driven by **what people think and believe**, not by static text alone. The book corpus
(chart patterns, crowd psychology, Wyckoff, Le Bon/Mackay, discounting, reflexivity) gives the
*timeless reasoning frameworks* — the "why narratives move price" engine. That engine is necessary but
**not sufficient**: to answer real questions traders actually ask, the system must fuse those
frameworks with **live, real-world facts fetched on demand**, then reason to a grounded prediction and
explain the trend.

The book-RAG explains the *mechanism*; a live layer supplies the *current state of the world*.

## The questions this must handle

These are event → entity → sector/stock → prediction + explanation queries:

1. **"What happens if Modi wins a majority?"**
   → fetch latest news, Budget details, government's stated future plans/policies →
   map to beneficiary sectors (capex/infra, defense, manufacturing/PLI, PSU, railways) →
   predict likely direction + explain the narrative (continuity, reform expectations, FII sentiment).

2. **"Which stocks improve if Nara Chandrababu Naidu wins (AP)?"**
   → resolve the entity (Naidu → TDP → Andhra Pradesh → Amaravati capital agenda, infra push) →
   fetch companies with AP/regional exposure and policy-linked beneficiaries (construction, cement,
   infra, power) → predict growth directions + explain.

The AI should also **explain the situation of the trend** — not just name stocks, but articulate the
belief/positioning/second-order chain that would drive the move, grounded in the corpus frameworks
(discounting mechanism, "buy the rumor sell the news", sector rotation, crowd euphoria, reflexivity).

## Architecture sketch — how the book layer + live layer combine

```
  QUERY ("what if Modi wins?")
    │
    ├─ 1. EVENT/QUERY PLANNER  — decompose into sub-queries: news, official docs (budget/policy),
    │        entity associations, sector mappings, historical analogs, current sentiment/positioning
    │
    ├─ 2. ENTITY RESOLUTION    — person → party → state/constituency → policy agenda → sectors → tickers
    │        (India-specific knowledge graph; disambiguation; VERIFY political↔company links, don't hallucinate)
    │
    ├─ 3. LIVE WEB RETRIEVAL   — engineered search: recency-first, source-quality-ranked, India-aware
    │        (NSE/BSE, moneycontrol, ET/Mint, budget.gov.in, SEBI, RBI, reputable media); extract FACTS
    │
    ├─ 4. FRAMEWORK RETRIEVAL  — the EXISTING book-RAG (lens framing → tag resolution → weighted RRF):
    │        surface the timeless concepts that EXPLAIN this situation (discounting, sector rotation,
    │        reflexivity, crowd/narrative psychology, "buy rumor sell news")
    │
    └─ 5. SYNTHESIS/PREDICTION — combine live FACTS + timeless FRAMEWORKS → a reasoned, scenario-based
             directional view with explicit assumptions + probabilities + an explanation of the trend,
             citing sources and separating FACT from INFERENCE.
```

Step 4 is what we've been building in `books/testbed`. Steps 1-3 and 5 are the new work.

## Web-search engineering requirements (the hard part)

- **Query planning / decomposition** — one event query fans out into typed sub-queries (news, official
  data, entity map, analogs, sentiment). Multi-hop: event → 1st/2nd/3rd-order effects.
- **Recency + source quality** — freshness-weighted; whitelist/rank sources; India-aware source set.
- **Entity resolution & a light knowledge graph** — person ↔ party ↔ state ↔ policy ↔ sector ↔ listed
  company. This is India-specific and is exactly where our corpus is weakest (US-centric). Political/
  regional↔company linkages must be **verified from sources**, never invented.
- **Sentiment / narrative extraction** — what does the crowd currently believe? consensus, positioning
  (FII/DII, options OI), the prevailing story. This is the "belief" signal the thesis hinges on.
- **Caching with TTL** — live data cached briefly, re-fetched per query; events invalidate.

## Grounding & guardrails (non-negotiable)

- Predictions are **scenarios with assumptions + probabilities**, never certainties. Not investment
  advice; carry disclaimers. Regulatory-sensitive (SEBI research-analyst rules) — legal review needed.
- **Cite sources**; explicitly separate FETCHED FACTS from MODEL INFERENCE.
- **No hallucinated links** — verify every political↔company / entity↔ticker association before using it.
- Timeliness honesty — state the as-of time of fetched data.

## How this ties to current work / corpus gaps

- The book-RAG is the reasoning engine for step 4; the v2 retrieval (framing weights + semantic-floor
  rerank + weighted RRF, see `books/testbed/PIPELINE.md`) already surfaces the right frameworks to
  *explain* a situation.
- Corpus frameworks that directly support this and are worth ensuring/adding: **reflexivity (Soros),
  narrative economics (Shiller), sector rotation, intermarket analysis, event-study/discounting**. The
  evaluation (`EVAL_REPORT.md`) already flagged **intermarket/macro and India-context as weak axes** —
  those are the same gaps this feature would lean on hardest.
- The **India-context gap is the critical blocker** here: political/sector/regional linkage is inherently
  India-specific and the corpus is US-centric. Filling India F&O + India market-structure resources
  (`RESOURCES.md`) is a prerequisite for this feature to work on Indian election/policy questions.

Related: this is an AI-first product capability — see [[manthan-ai-first-direction]].
