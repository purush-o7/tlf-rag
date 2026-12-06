# Runtime engines & market-aware caching (FUTURE WORK)

Status: **future work — documented, not built.** Runtime companion to
`11-live-event-narrative-retrieval.md`. Defines (a) the **modular engine** decomposition of the live
analysis system and (b) the core of this doc — a **market-hours-aware caching** strategy so we never
recompute an expensive analysis when nothing has actually changed.

## Motivation
Analyzing a stock is expensive (several LLM calls + web fetches + retrieval). But most inputs don't
change every second:
- The book-framework knowledge is **static**.
- **Outside market hours** price and positioning are **frozen at last close**.
- The entity graph (who owns what, which sector benefits) is **near-static**.

So: **(a)** within a session, reuse a completed analysis; **(b)** across sessions, if the market is
closed, an analysis computed once is valid **until the next session open** — cache it and serve
everyone from it. That's the key insight: out-of-hours, *one* analysis serves *many*, saving time and
compute. During hours, it refreshes on a short/event-driven basis.

## Design principle: modular engines
Decompose into independent, single-responsibility engines with clean interfaces — each independently
testable, swappable, scalable, and (critically) **independently cacheable with its own freshness
policy**. Mirrors the modular book-pipeline design. Common contract:

```
Engine.run(request) -> { result, freshness }
freshness = { as_of, valid_until, market_state_version, invalidation_keys[] }
```

### The engines
1. **Intent/Query** — question → entities (tickers/sectors/people), intent, horizon. (fast LLM/rules)
2. **Entity/Knowledge** — entity → sector → listed companies (India knowledge graph). Near-static.
3. **Market Data** — price/volume/technicals for a ticker. *Reuse the existing ticker service.* Market-hours-sensitive.
4. **News/Event (WEB)** — latest news/filings/events via engineered web search. Short TTL, event-driven.
5. **Sentiment/Positioning** — FII/DII flows, options OI, social sentiment. Market-hours-sensitive.
6. **Framework Retrieval** — the book-RAG (lens framing → tag resolution → weighted RRF). Static corpus → highly cacheable. **This is what we've already built.**
7. **Synthesis/Analysis** — LLM combining all inputs → analysis/prediction + explanation. Expensive. Cacheable *by market state*.
8. **Cache/Calendar (cross-cutting)** — market-calendar-aware caching, session reuse, invalidation.

The orchestrator composes 1→(2,3,4,5,6 in parallel)→7; the Cache engine **wraps every other engine**.

## Web engineering (News/Event + Market Data) — depth
Expands stage 3 of doc #11.
- **Provider abstraction** — pluggable sources behind one interface (web search, news API, NSE/exchange feeds, filings). Swap providers without touching callers.
- **Query planning** — decompose entity+intent into typed sub-queries (news, filings, official data, analogs); multi-hop for 2nd/3rd-order effects.
- **Source quality + recency** — whitelist/rank (NSE/BSE, SEBI/RBI, moneycontrol/ET/Mint, company IR); freshness-weighted; India-aware.
- **Extraction** — fetch → clean → structured facts (headline, timestamp, entities, sentiment, source); **dedup** near-identical stories.
- **Rate-limit / cost control** — per-provider budgets + backoff, and caching (below) so the same news isn't refetched within its TTL.
- **Guardrails** — verify entity↔ticker/company links *from sources*; separate FACT (fetched, cited) from INFERENCE.

## The caching strategy (the core)
**Right TTL = how fast the underlying thing changes.** Different data → different policy:

| layer | changes when | during market hours | outside hours |
|---|---|---|---|
| Book-framework retrieval | corpus updates | cache ~indefinitely (corpus-version key) | same |
| Entity/knowledge graph | slowly (news/policy) | days–weeks | days–weeks |
| Historical price/technicals (≤ last close) | at close | frozen until next session | frozen |
| Live price/ticks | every tick | seconds–minutes | **frozen at last close → until next open** |
| News/events | anytime | minutes + event-driven | longer, but event-driven invalidation |
| Sentiment/positioning | during session | minutes | frozen → until next session |
| **Final analysis** | = min(TTL of its inputs) | short (1–15 min or on material move) | **valid until next session open → cache long** |

The analysis **inherits the freshness of its inputs**. Computed after close on frozen inputs → valid
until the next market event → cache until next open. That's where the big savings are.

### Cache layers
- **Session cache** (in-proc / per-conversation) — reuse within a session (the explicit ask). Key: `(ticker, market_state_version, question_fingerprint)`.
- **Shared cache** (Redis/DB, cross-user) — out-of-hours, one RELIANCE analysis serves everyone until next open. **Biggest compute win.**
- **Persistent** (DB) — analysis history for audit/UX ("your last analysis of X").

### Cache keys
- Framework retrieval: `hash(normalized_situation) + corpus_version`
- Market data: `(ticker, timeframe, session_date)`
- News: `(entity, time_bucket)`
- Analysis: `(entity, question_fingerprint, market_state_version, inputs_hash)`

**`market_state_version`** = a token that flips on every market-state transition (open, close, material
event). Anything keyed with it **auto-invalidates at the boundary** — the mechanism that makes
out-of-hours caching safe.

### Invalidation triggers (event-driven, not just TTL)
- Session **open/close** transition (market calendar) → bump `market_state_version`
- **Material news/event** for an entity (News Engine emits) → invalidate that entity's analysis + sentiment
- **Significant intraday move** (> threshold / circuit) → invalidate that ticker's live artifacts
- **Corpus update** → invalidate framework cache
- User explicit **refresh**

**Never serve stale:** every artifact carries `as_of` + `valid_until` + `market_state_version`; a hard
guard refuses a cached analysis whose `market_state_version` ≠ current — so we never serve a pre-crash
bullish take after a gap-down.

## Market calendar dependency
Needs an NSE market-calendar service: hours (09:15–15:30 IST), holidays, special sessions (Muhurat),
pre-open. **Reuse/extend the existing market-hours logic in the ticker service.** It drives every
market-hours-aware TTL and the `market_state_version`.

## How it composes with what exists / #11
- The **Framework Retrieval Engine = the book-RAG we built** (already static-cacheable).
- The **Synthesis Engine = doc #11's prediction flow** (fetch facts + frameworks → scenario prediction).
- **Ticker service** → Market Data Engine + calendar. **`get_tenant_llm`/BYOK** → Intent + Synthesis.
- **Postgres (+ optional Redis)** → shared/persistent cache; pgvector already backs the framework layer.
- Build engines as classes sharing the `Engine` contract; a **cache decorator wraps any engine** —
  so caching is orthogonal and each engine stays simple.

## Guardrails recap
as-of + `market_state_version` on everything (refuse stale); FACT vs INFERENCE separation with
citations; not investment advice / scenario framing / SEBI compliance (per #11).

Related: [[manthan-live-event-prediction]], builds on the book-RAG ([[manthan-book-rag-testbed]]).
