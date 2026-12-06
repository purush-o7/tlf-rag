# Manthan book-RAG — end-to-end system flow

The complete pipeline: raw books → concept-units → canonical tags → situation-aware retrieval.
Validated in this testbed; the design is what productionizes into `be_manthan`.

---

## 1. Corpus build (`books/pipeline/`, per-book folders in `books/processed/<slug>/`)

**44 books → 12,756 tagged concept-units** (incl. 3 web-sourced India F&O concept docs — max-pain, OI,
PCR, India VIX, FII/DII, rupee-sector, STT, circuits, expiry regime — compiled from Zerodha Varsity +
NSE/SEBI official, 58 units, filling the India *concept* gap). Phases:
1. **Extract** — loaders (txt/pdf/epub) → OCR scanned pages (pdftoppm+tesseract) → clean text.
2. **Structure** — detect chapters (outline → headings → toc → allcaps → whole-text). **Coverage
   guard**: a detector is rejected if its spans cover <55% of the text (caught Grimes, whose PDF
   outline had only back-matter bookmarks → 86% of the book was silently dropped; guard recovered it
   14%→99%, 18→471 units).
3. **Figures** (`claude -p` Sonnet vision → verbal descriptions of charts). Caption-based by default;
   **`figures: all` mode** (render+describe *every* page, generic content prompt, order-based merge)
   for diagram/slide books whose content is in UNLABELED vector charts (e.g. the NSE option-strategies
   booklet — caption detection found 0, all-pages recovered 14 strategy units).
4. **Dissect** (`claude -p` Sonnet) — chapters → atomic, self-contained **concept-units**, each with
   `concept, category, synopsis, content, psychology, tags[], keywords, signals`.

Concept-units are **atomic and non-overlapping** (no sliding-window chunking) — the LLM segments by
idea, so each vector is sharp. Embedded per-unit (synopsis+content) with **voyage-4-large, 1024-dim**.

## 2. Canonical tag vocabulary (15 lenses)

Raw tags (11,679 distinct) → **7,945 canonical concepts**, each assigned one of **15 lenses**
(crowd-psychology, trader-psychology, behavioral-bias, chart-pattern, candlestick, volume,
price-action, trend-framework, indicator, risk, options, news-reaction, india-context, **futures**,
**macro-intermarket**).

Built by **batched map-reduce** (13 per-category agents canonicalize their batch → union): a single
global pass over-merged (723 canonicals → dipped equity/psych); the batched approach preserves
distinctions (`fear≠panic≠capitulation`, `double-top≠triple-top`). Merging is intentionally light —
what matters is the *retrieval mechanism* (below), which is vocab-size-independent, so granular is safe.
Files: `tag_map_v2.json` (raw→canonical), `tag_lens_v2.json` (canonical→lens).

## 3. Retrieval — the enriched-query flow (`run.py::path_lens_tag`)

Running example: `banknifty-iv-crush` — "RBI-policy morning, Bank Nifty options richly priced, IV far
above normal, everyone expects a big move."

```
SCENARIO
   │
   ├─ FRAME (claude -p Sonnet) — pick relevant lenses, write a phrase + importance WEIGHT (1-5) each
   │     options[5] "IV crush setup — premium priced for a big move"
   │     india-context[3] "Bank Nifty F&O premiums spike ahead of RBI policy"  ...
   │
   └─ per lens:
        1. embed the lens phrase → pv
        2. RESOLVE nearest in-lens canonical tags; DEDUP near-synonym resolutions (cos>0.95)
           options → implied-volatility, volatility-skew, vega-risk, event-premium ...
        3. ENRICH the query:  enriched = normalize(pv + 0.5·centroid(resolved tag vectors))
           (the tags pull the query toward the corpus's real vocabulary)
        4. CANDIDATE POOL = top-15 units by cosine(enriched, unit) over the WHOLE corpus
           (semantic → never bloats with vocab size; no category gate; works for futures/macro too)
   │
   └─ FUSE — weighted RRF across lenses:  rrf(u) = Σ_lens  w_lens · 1/(k + rank_in_lens)
        w_lens from the AI's importance weight, blended with uniform (tilt=0.75) so no framed lens is zeroed.
```

**Why this shape** (each piece earned by an ablation):
- **AI-assigned lens weights** (not cosine) — the model knows `options` is the crux, `india` is flavor.
- **Query enrichment, not exact-string tag overlap** — a unit tagged `breakout` still matches a
  resolved `break-out` because the tags enrich the *query embedding*, not a string match. This is the
  fix that broke the score ceiling (see §4).
- **Semantic candidate pool, not tag-membership** — tag-membership bloated to 45% of the corpus for
  tag-rich lenses (price-action) and killed the lens's focus. Semantic top-N is always focused.
- **Weighted RRF** — rank-based, so cosine-magnitude differences across lenses don't matter.

Config: `enrich=0.5` (tuned: 0.35→3.58, 0.5→3.92, 0.65→3.87), `dedup=0.95`, `pool=15`, `k_tags=8`,
`k_rrf=10`, `tilt=0.75`.

## 4. Evaluation (`evaluate.py`, `judge.py` — LLM judge, 38 scenarios across every axis)

**⚠️ Eval variance ~±0.3.** The judge and the framing (`claude -p`) are non-deterministic — two runs
of the *identical* enrich=0.5 config scored 3.92 and 3.63. So single-run overall numbers and small
differences are NOT reliable; **small-N axes (india/price-action/futures have 2–5 scenarios) swing by
0.5+ between identical runs.** Only large, cross-baseline changes are trustworthy. For a reliable
production benchmark: average 3+ runs per config, add scenarios per axis, and/or cache framing to
remove that source of variance.

**Journey (robust deltas only):**
```
3.21   original corpus (28 books)
~3.6-3.9   + gap-fill books (41 books) + granular vocab + enriched-query flow
3.97   + India concept docs (44 books, 12,756 units) — india axis 2.4→4.20 (all 5 scenarios +1-2)
```
Weak axes lifted hard and repeatably: **futures 0.5 → ~3.3-3.75, forex 2.0 → 4.0, india 2.6 → ~2.4-3.0.**
The enriched-query flow is a real win (removed the candidate-pool bloat + tag fragmentation); the exact
overall (~3.6-3.9) and the `enrich` value (0.5 is a fine default, 0.35-0.65 all within noise) are not
worth micro-tuning on single runs.

Typical by-axis (enrich=0.5): candlestick ~4.3-4.7, psychology 4.25, equity ~3.9-4.3, options ~3.8-4.0,
forex/commodities 4.0, futures ~3.25-3.75, adversarial ~3.0-3.3, index-india ~2.4-3.0.

## 5. Open items

- **India CONCEPTS — FIXED (2026-07-26).** max-pain / FII-DII / STT were 0-unit content gaps; fetched
  from Zerodha Varsity + NSE/SEBI and processed into 58 concept-units. Direct retrieval now returns the
  right units (max-pain 0.45→0.62 to `Max Pain Pinning`; FII-DII 0.29→0.44; STT 0.43→0.58 to the actual
  STT unit). **Split rule**: the corpus holds India *concepts*; live India *values* (today's FII-DII,
  current max-pain, OI/PCR, India VIX) are fetched at query time by the runtime layer (task #58 / docs
  #11-12), never stored. India live-data source note: NSE.com has bot-protection; use official
  circulars/broker corroboration + reconfirm time-sensitive figures.
- **options 3.80** — the one axis the enrich=0.5 tradeoff slightly costs (0.65 recovers it but loses
  more elsewhere). Per-lens enrich tuning could recover it without the global cost.
- **Productionize** — port to `be_manthan`: schema redesign (`docs/rag/10-book-schema-redesign.md`) +
  domain schemas (`docs/rag/13-schema-separation.md`), carrying tag_map_v2 + per-concept lens onto
  `book_chunks`, and porting this exact retrieval flow (frame→resolve+dedup→enrich→semantic pool→RRF).
  Runtime + caching design in `docs/rag/11` and `docs/rag/12`.
