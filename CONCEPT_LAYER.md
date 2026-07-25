# The Concept Layer — lens-scaffolded retrieval over the book corpus (v2)

> Design decision (updated 2026-07). The book corpus is not just passages to retrieve — it's an
> **active reasoning lens**: the AI uses it to *recognise* a live situation across every relevant
> facet (psychology, crowd emotion, chart, volume, risk…) and to *decide what to search for* (keyword
> expansion) across news / sentiment / history. This v2 replaces the "heavy tag catalog the agent
> filters on" model with **lens-scaffolded framing + query-time semantic tag resolution** — the tag
> vocabulary is an *embedded index the AI queries*, never a list injected into the prompt.

## The core shift from v1

| | v1 (superseded) | v2 (this doc) |
|---|---|---|
| Tag vocabulary | Controlled list the agent **filters on** — implies putting tags in the prompt | An **embedded index** the AI resolves against at query time — never in the prompt |
| How the AI frames a situation | One blob → match concepts | **Per-lens** framing across the 13 dimensions (guarantees multi-facet coverage) |
| Phase 2.5 | Heavy LLM dedup → full canonical catalog | Light: **embedding-cluster** the 8,171 raw tags → ~300–600 canonical tags → embed as the resolution index |
| Retrieval | tag-filter + concept embed | lens framing → per-lens tag resolution → multi-facet passage retrieval |

Why the shift: there are **8,171 near-unique raw tags** across 8,282 units. A controlled list large
enough to be useful is too heavy to sit in the prompt every turn, and enumerating it also *biases* the
AI to our words. Making tags a queryable embedded index is zero prompt-context, unbiased, and resolves
synonyms ("H&S" ≈ "head and shoulders") for free by embedding proximity.

## Two layers, two jobs (unchanged)

| Layer | What it is | Job |
|---|---|---|
| **Passage layer** | concept-units → embeddings (Phase 2 ✅ / Phase 3) | **depth + citations** — the detailed teaching the RAG retrieves |
| **Index layer** | canonical **tags** (+ concept names) as an embedded resolution index (Phase 2.5) | **route & expand** — resolve the AI's free-form framing to tags; drive keyword expansion |

The index layer is the **router**; the passage layer is the **evidence**.

## The 13 lenses (the "factors" handed to the AI)

These are the coverage dimensions (from `COVERAGE.md`) and the unit `category` values. The AI is given
**only these lens labels + a one-line hint each** (tiny context) — never the tag list:

| Lens | Covers |
|---|---|
| crowd-psychology | manias, panic, herding (Le Bon, Mackay, Selden, Lefèvre) |
| trader-psychology | discipline, fear/greed, tilt (Douglas, Steenbarger, Elder) |
| behavioral-bias | loss aversion, anchoring, randomness (Kahneman, Taleb, Zweig) |
| chart-pattern (reversal/continuation) | H&S, tops/bottoms, triangles, flags… (Bulkowski, Edwards&Magee, Schabacker) |
| candlestick | session-level emotion (Nison) |
| volume | smart-money accumulation/distribution (Coulling, Wyckoff) |
| price-action | bar-by-bar structure (Brooks, Grimes) |
| trend-framework | Dow / Wyckoff / Elliott (Hamilton, Nelson, Wyckoff, Trivedi&Kyal) |
| indicator | RSI/MACD/oscillators, intermarket (Murphy, Elder) |
| risk | position sizing, survival (Elder, Douglas) |
| options | IV = price of fear (Natenberg) |
| news-reaction | how the market discounts information (Hamilton, Nison, Lefèvre) |
| india-context | NSE/BSE, Bank Nifty/Nifty F&O, taxation (Gujral, Shah, Trivedi&Kyal) |

## The analysis loop (v2)

```
live situation (a stock / chart / news event)
   │
   ▼
[1] FRAME — the AI describes the situation through the RELEVANT lenses only (13-factor scaffold).
   │        It picks & weights which lenses apply; skips the rest. ~free (labels only, no tag list).
   │   e.g. gap-down bounce on light volume →
   │        chart-pattern: "gap down, possible dead-cat bounce, failed recovery"
   │        volume:        "bounce on declining volume — no conviction, distribution"
   │        crowd-psych:   "panic sell then hope-driven bounce; retail bottom-fishing"
   │        behavioral:    "loss aversion, anchoring to pre-gap price"
   │        risk:          "falling knife — avoid averaging down"
   ▼
[2] RESOLVE — per lens: embed the lens phrase → nearest-match to the canonical tag index
   │          (searched WITHIN that lens's tag subspace → precise, small search space).
   ▼
[3] RETRIEVE — pull concept-units across ALL active lenses (dense/hybrid over the passage layer,
   │           boosted/filtered by the resolved tags). Guarantees the chart read AND the psychology.
   ▼
[4] EXPAND — pull the units' news_sentiment keywords → the terms to search externally.
   │
   ▼
[5] FETCH — news, sentiment, historical analogs, live price/volume (external / Manthan feeds).
   │
   ▼
[6] SYNTHESISE — read it through the combined lenses, with citations back to the passages.
```

The books power **[1]–[4], [6]**. News is live (not in the books) — the books are the lens to read it.
The lens scaffold in **[1]** is what makes retrieval multi-facet **by construction**, not by luck.

## Concept-unit schema (already produced — Phase 2 ✅)

Every one of the 8,282 units already carries:

```json
{
  "title": "...",
  "concept": "Head and Shoulders Top",          // canonical name if applicable, else null
  "category": "reversal",                          // one of the 13 lenses
  "tags": ["reversal","bearish","topping","neckline","volume-confirmation"],
  "synopsis": "1–2 sentence teaching",
  "signals": ["three peaks, middle highest", "neckline break on rising volume"],
  "psychology": "distribution, failed optimism, smart money exiting",
  "keywords": { "chart": [...], "news_sentiment": [...] },   // the "both ways" expansion
  "content": "the verbatim passage (+ merged [FIGURE …] chart descriptions)",
  "_source": { "book": "...", "chapter": "...", "passage": N }
}
```

Field quality (audited): title/synopsis/content/tags ~100%, keywords 99.8%, signals 97%,
psychology 85% (empty where n/a). Median content 2,101 chars. This layer is **done and high quality**.

## Phase 2.5 — build the resolution index (light, embedding-driven)

Not the heavy LLM catalog of v1. Mechanical + cheap:

1. **Collect** all distinct tags (8,171) and concept names (7,308 named) from the units.
2. **Embed** them (Voyage).
3. **Cluster** by embedding similarity → collapse each cluster to one **canonical tag** (~300–600).
   The LLM only *names* clusters (one cheap call per cluster batch), it does not re-read the corpus.
4. **Emit**: `tags.json` (canonical tag → members, per-lens) + the embedded **tag index** for
   query-time resolution. Keep each unit's **raw tags** too, as filter metadata.
5. (Optional) a light **concept record** per canonical concept name, aggregated from its member units
   — definition/signals/keywords/psychology + provenance links. Original synthesis, not copied text.

## Phase 3 — embed + store

- **Passage vectors**: embed each unit's `content` (+ synopsis) → `book_chunks` (Voyage, voyage-4-large).
- **Tag index**: the canonical tags embedded → the resolution index (its own small table/index).
- **Filter metadata**: keep `category` + raw `tags` on each chunk (GIN index) for boosting/filtering.
- Strict-BYOK embedding rules apply (tenant Voyage key).

## Open question for the next brainstorm

**Is per-lens tag resolution a *required* step or an *optional precision layer*?**
Plain semantic retrieval (embed the AI's framing → retrieve passages directly) already gets most of the
way. Tags earn their keep for (a) **precision filtering** ("only bearish + reversal + volume-confirmation")
and (b) **keyword expansion** (the news_sentiment side, which pure passage retrieval can't do). Lean:
build it as an optional precision/expansion layer and **A/B it against plain retrieval on a gold set** —
keep it where it measurably lifts results. To decide next session.

## Integration with Manthan

- Passages → `book_chunks` (exists). Add the small **tag-index** table + keep `category`/`tags` on chunks.
- The AI agent gets a retrieval tool that runs the v2 loop: **lens framing → resolve → multi-facet
  retrieve → expand**. Complements the existing `search_books`.

## Status

- Phase 1 (chapters): ✅
- Phase 1.5 (figures → verbal, 1,673 charts merged): ✅
- Phase 2 (dissect → **8,282 tagged concept-units**, full 28-book corpus): ✅
- Phase 2.5 (resolution index) + Phase 3 (embed/store): **next — brainstorm the retrieval model first.**
