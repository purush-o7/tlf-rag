# Pipeline

There are two halves. **Ingest** is offline and runs once per book: it turns a book into concept units. **Query** runs live: it turns a question into ranked units and a cited answer.

## 1. Ingest: book → concept units

Code: `app/modules/corpus/ingest/`. CLI: `python -m app.modules.corpus.ingest.cli`.

| Stage | Command | Output (`data/processed/<slug>/`) |
|---|---|---|
| Load + clean | `run --book SLUG` | text from `.txt`/`.epub`/`.pdf` (OCR with tesseract for scanned pages), with source-specific cleaners for Gutenberg and archive.org OCR |
| Structure | (part of `run`) | `chapters/`, split by a detector chain: EPUB nav → PDF outline → printed TOC → headings → ALL-CAPS |
| Figures | `figures --book SLUG` | figure pages rendered (`pdftoppm`) and described by Claude vision; with `--merge`, the descriptions are merged into `chapters_annotated/` |
| Dissect | `dissect --book SLUG` | `units/*.json`: each chapter is cut into passages, and Claude splits each passage into **concept units** |

A concept unit is the retrieval atom:

```json
{"concept": "...", "category": "psychology", "synopsis": "...", "content": "<verbatim passage text>",
 "psychology": "...", "tags": ["panic", "margin-call", ...]}
```

Its id is `<slug>/<chapter>/p<passage>/<n>`. The embedded text is `synopsis + "\n" + content`, truncated to 16k characters.

`figures` and `dissect` call the Claude API by default. `--backend claude-code` sends them through the `claude -p` CLI instead, as the original pipeline did.

## 2. Tags → vocabulary → lenses

Code: `app/modules/tags/`. Script: `python -m scripts.build_tags`.

The units carry about 2.9k raw tags (`breakout`, `break-out`, `breakouts`, …). Two builders turn them into canonical tags:

- `--mechanical`: lexical normalisation, a stoplist, then an embedding-cluster merge of near duplicates. Writes `tag_map.json` and `tag_vocab.json`.
- `--llm`: a batched map-reduce in which Claude assigns each raw tag a canonical name and one of the 15 lenses (`lenses.py`). Writes `tag_map_v2.json`, `tag_lens_v2.json` and `tag_taxonomy_llm.json`. Retrieval prefers these files when they exist.

Tags that appear in fewer than `min_tag_freq` (2) units are dropped. On the current corpus that leaves **892 canonical tags**, each embedded once and owned by one lens.

## 3. Index

Code: `app/modules/retrieval/index.py`. Script: `python -m scripts.build_index`.

The index holds everything in memory:

- a unit matrix (1,576 × 1024, L2-normalised)
- a tag matrix (892 × 1024) with each tag's lens
- a pure-Python Okapi BM25 over `concept + tags + synopsis + content`

Voyage vectors are cached per text under `data/cache/embeddings/`, keyed by `sha256(provider, model, input_type, text)`. The built matrices are saved to `data/index/`, which is committed so a clone starts without embedding anything. The saved copy is used only while the unit ids, model and vocabulary still match.

## 4. Query: TLF retrieval

Code: `retrieval/frame.py`, `retrieval/lens_fusion.py`, `retrieval/fusion.py`, `retrieval/service.py`.

TLF has two framing styles. `tag_framing` picks between them, and it defaults to blind until the eval says otherwise.

### Tag-aware framing (`tag_framing=true`)

The tags are a map of what the knowledge base holds. Claude reads that map before it writes the searches, so each search is aimed at material that exists.

```
question ──► FRAME (Claude, JSON schema)
               system (cached): instructions + KNOWLEDGE MAP
                 = every lens, its hint, and every canonical tag in it with its passage count,
                   e.g. "risk: risk-management (81), position-sizing (38), stop-loss (36), …"
               returns, per relevant lens:
                 weight 1–5 · 1–3 search questions in the corpus's vocabulary · 2–6 tags they target
               plus not_covered: angles the question needs that the map has no material for
         ──► drop tags not in the map; embed every search question (Voyage, one batch)
         ──► for each lens:
               one top-15 list per search question (cosine over the whole corpus)
               TAG LANE: units carrying the chosen tags, more of them first (ties: cosine to question 1)
               merge the lens's lists by RRF (k=10)
         ──► weighted RRF across lenses (k_rrf=10, w = 0.75 · importance-share + 0.25 · uniform)
         ──► (optional) Voyage rerank-2.5 over the top 30, against the original question
```

The knowledge map is about 3,800 tokens and is the same for every question. It is sent as a cached system prompt, so each question pays for the map only on a cache miss. `tag_lane=false` turns off the tag lane, which isolates what the tags add through the wording alone. The response carries each lens's questions, its chosen tags with passage counts, and `not_covered`, and the page shows all three.

### Blind framing (`tag_framing=false`, the original)

```
question ──► FRAME (Claude, JSON schema)        {lens: {phrase, weight 1–5}} from lens names + hints only
         ──► embed every phrase (Voyage, one batch)
         ──► for each lens:
               resolve the k_tags=8 nearest canonical tags *inside that lens*,
                 skipping any tag with cosine > 0.95 to one already kept
               q = normalize(pv + 0.5 · centroid(resolved tag vectors))       tag enrichment
               pool = top-15 units by cosine(q)
         ──► weighted RRF across the lens pools
               score(d) = Σ_lens w_lens / (k_rrf=10 + rank_lens(d))
               w = 0.75 · importance-share + 0.25 · uniform                    tilt
         ──► (optional) Voyage rerank-2.5 over the top 30
```

Here the tags never reach Claude. They only nudge each phrase's vector toward the average of nearby tag vectors. Both evals found that this enrichment hurts (see EVAL.md).

Three settings exist for the eval's ablations and are off by default: `max_lenses` keeps only the N heaviest lenses, `min_lens_weight` drops lenses weighted below it, and `query_lane` adds a plain dense list on the raw question to the fusion with that share of the weight.

Each hit records the lens that contributed most to it. The response carries a per-lens trace (phrase, weight, share and resolved tags), which the UI shows.

The baselines use the same index:

| Mode | How it ranks |
|---|---|
| `bm25` | BM25 alone |
| `dense` | cosine to the embedded question |
| `hybrid` | RRF of dense and BM25 (k=60) |
| `tlf` | the steps above. If FRAME returns no lenses, it falls back to `dense` |

Every mode can add `rerank`.

## 5. Answer

Code: `app/modules/answer/service.py`.

The top-k units (8 by default) are numbered and passed to Claude. The instructions are to answer **only** from those sources, cite each claim as `[n]`, say so when the sources do not cover the question, and give no financial advice. The response lists which `[n]` the answer actually cited.

## 6. Eval

Code: `app/modules/eval/`. Script: `python -m scripts.run_eval --multifacet`. Results: [EVAL.md](EVAL.md).

The report is ordered by what TLF claims to do.

- **Multi-facet questions** (`multifacet.py`, `multifacet_harness.py`): this is the main test. Each question is one plain message a trader might send ("…what does this mean?"). It is built from three passages in different lenses, so a full answer needs all three angles. The steps:
  - Claude picks an anchor passage plus two candidates from other lenses, writes the situation without the passages' wording, and states what a good analysis needs from each angle (the facets).
  - Every method gets the same single question. The top 10 of every variant and every framing run are pooled. Claude reads each pooled passage in full, the same text an answer would see, and grades it 0/1/2 for **overall** usefulness to the situation (aspects outside the three angles count) and 0/1/2 for each angle (any example or wording that teaches the idea counts). A seeded sample of 200 passages is graded a second time, and the report gives the agreement (exact, within one, weighted kappa).
  - Retrieval is scored with these metrics:
    - **nDCG@10**: overall grades, gain 2^g − 1. It asks whether these are the most relevant passages, best first.
    - **α-nDCG@10**: angle grades; an angle's gain halves each time it repeats. It rewards relevance plus spread across the angles.
    - **Angles covered**: the share of angles with a grade-2 passage.
    - **All 3**: whether every angle has one.
    - **First-hit RR**: how high each angle's first grade-2 passage ranks.
    - **P@10 ≥ 1** and **P@10 = 2**: the share of the top 10 graded at least 1, and exactly 2, overall.
  - TLF is framed 3 times per question and reported as the mean and the spread.
  - Comparisons use a paired bootstrap over the same questions.
  - `docs/eval_viewer.html` shows every question with each method's top 10 and every grade (`python -m scripts.build_viewer` rebuilds it).
  - An earlier answer-level run is kept in the report: each method's top 8 answered with the `/ask` prompt, scored by an answer judge and a blind A/B judge.
- **Ablations:** `tlf (no tag enrichment)` (enrich=0), the top 3 or 4 lenses only, lenses weighted 2+ only, and the raw-query lane. The tag-aware framing runs as `tlf-tags`, `tlf-tags, no tag lane` and `tlf-tags + rerank`, with its own 3 cached framing runs.
- **Scenarios:** 38 situational questions, each with expected concepts. A Claude judge grades whether the top 12 covers them, and a corpus-coverage check flags expectations the corpus cannot meet.
- **Gold set (lookup):** 160 units are sampled, stratified so each book has at least 5, and Claude writes one question per unit. The metrics are Recall@1/5/10, MRR and nDCG@10. This measures finding one passage from a paraphrase of it, which is not what TLF is built for, and it favours a single dense query.

Every stage caches to `data/eval/`, so a stopped run resumes and a re-run only re-scores.

## Claude API usage

| Call | Effort | Output |
|---|---|---|
| FRAME (blind / tag-aware with the cached knowledge map) | low | JSON schema (lens enum) |
| Answer | medium | text |
| Judges (scenario, relevance grades, answer, pairwise), gold questions, taxonomy | low | JSON schema |
| Multi-facet question writing | medium | JSON schema |
| Dissect, figure descriptions (ingest) | n/a | text |

Every call goes to `claude-opus-5-5` with adaptive thinking. Server-side fallbacks are on by default (`LLM_FALLBACKS`). A refusal raises `UpstreamError` (HTTP 502) instead of returning partial text.
