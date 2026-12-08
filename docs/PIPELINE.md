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

## 4. Query: map-guided search

Code: `retrieval/questions.py`, `retrieval/service.py`, `retrieval/fusion.py`.

`map` is the default mode. The tags are a map of what the knowledge base holds; Claude reads that map before it writes the searches, so each search is aimed at material that exists. The base prompt is generic: it never says what the corpus is about, so the only clues come from the map.

```
question ──► QUESTIONS (Claude, JSON schema)
               system (cached): generic instructions + KNOWLEDGE MAP
                 = every lens, its hint, and every topic (or canonical tag) in it with its passage count,
                   e.g. "risk: risk-management (81), position-sizing (38), stop-loss (36), …"
               returns 3–5 search questions in the corpus's vocabulary, each with 1–4 tags it targets,
               plus not_covered: what the question needs that the map has no material for
         ──► drop tags not in the map; embed every search question (Voyage, one batch)
         ──► each search question: hybrid search, top 30
               = RRF (k=60) of its dense list and its BM25 list
         ──► merge the question lists by RRF (k_rrf=10)
         ──► Voyage rerank-2.5 over the top 30, against the original question
```

By default the map lists 174 topics (`map_terms="topics"`) and each question runs a hybrid search. The setup that did best with the generic prompt is the tag map with dense search (`map_terms="tags"`, `map_search="dense"`); see the [README](../README.md#results).

The knowledge map (about 6,000 characters for topics, 18,000 for tags) is the same for every question. It is sent as a cached system prompt, so each question pays for the map only on a cache miss. If Claude writes no questions, the search falls back to `hybrid` and keeps `not_covered`. The response carries the questions, their tags with passage counts, and `not_covered`; the page shows them, and each hit records which question found it.

`map_guided=false` writes the questions from the base prompt alone, to measure what the map adds.

### Other modes

| Mode | How it ranks |
|---|---|
| `bm25` | BM25 alone |
| `dense` | cosine to the embedded question |
| `hybrid` | RRF of dense and BM25 (k=60) |
| `tlf` | the earlier blind lens fusion, kept for comparison (below) |

Every mode can add `rerank`; the API turns it on by default.

`tlf` (`retrieval/frame.py`, `retrieval/lens_fusion.py`): Claude picks lenses from their names and hints only and writes one phrase per lens with a weight 1–5. Each phrase is pulled toward the vectors of its nearest in-lens tags, retrieves a top-15 pool, and the pools fuse by weighted RRF. Here the tags never reach Claude, and the eval found the vector pull hurts. If FRAME returns no lenses, it falls back to `dense`.

## 5. Answer

Code: `app/modules/answer/service.py`.

The top-k units (8 by default) are numbered and passed to Claude. The instructions are to answer **only** from those sources, cite each claim as `[n]`, say so when the sources do not cover the question, and give no financial advice. The response lists which `[n]` the answer actually cited.

## 6. Eval

Code: `app/modules/eval/`. Script: `python -m scripts.run_eval --multifacet`. Results: [EVAL.md](EVAL.md).

- **Context retrieval** (`multifacet.py`, `multifacet_harness.py`): this is the main test. Each question is one plain message a trader might send ("…what does this mean?"), built from three passages in different parts of the books, so thinking it through needs several pieces of context.
  - Claude picks an anchor passage plus two candidates from other lenses and writes the situation without the passages' wording.
  - Five variants: `dense + rerank` and `hybrid + rerank` (one search on the user's own words), and questions written with no map, the tag map and the topic map, each with dense search and rerank.
  - The top 10 of every variant and run are pooled, with passages graded in earlier runs. Claude reads each pooled passage in full and grades how useful it is for thinking the situation through, 0/1/2. Grades already made are reused, so a new variant only pays for passages not seen before. A fixed sample of 200 passages is graded a second time, and the report gives the agreement (exact, within one, weighted kappa).
  - Two metrics: **nDCG@10** (overall grade, gain 2^g − 1: are the most useful passages at the top?) and **useful in top 10** (share graded at least 1).
  - Question writing is run 3 times per question and reported as the mean and the spread. Comparisons use a paired bootstrap over the same questions. The decision rule, fixed before the run: the topic map must beat no-map questions on nDCG@10 with a paired interval that excludes 0.
  - `docs/eval_viewer.html` shows every question with what map mode searched for, each method's top 10 and every grade (`python -m scripts.build_viewer` rebuilds it).
  - The earlier multi-angle run (lens fusion, angle coverage, answer judging) is kept in `docs/history/eval-2026-12-06-multi-angle.md`.
- **Confirmation run** (`data/eval/confirm/`): 130 new situations and the generic prompt, with and without the tag map. This is the README's main result. `python -m scripts.score_confirm` re-scores it offline.
- **Scenarios:** 38 situational questions, each with expected concepts. A Claude judge grades whether the top 12 covers them, and a corpus-coverage check flags expectations the corpus cannot meet.
- **Gold set (lookup):** 160 units are sampled, stratified so each book has at least 5, and Claude writes one question per unit. The metrics are Recall@1/5/10, MRR and nDCG@10. This measures finding one passage from a paraphrase of it, which favours a single dense query.

Every stage caches to `data/eval/`, so a stopped run resumes and a re-run only re-scores.

## Claude API usage

| Call | Effort | Output |
|---|---|---|
| QUESTIONS (map mode, with the cached knowledge map) | low | JSON schema |
| FRAME (tlf mode) | low | JSON schema (lens enum) |
| Answer | medium | text |
| Judges (scenario, relevance grades), gold questions, taxonomy | low | JSON schema |
| Multi-facet question writing | medium | JSON schema |
| Dissect, figure descriptions (ingest) | n/a | text |

Every call goes to `claude-opus-5-5` with adaptive thinking. Server-side fallbacks are on by default (`LLM_FALLBACKS`). A refusal raises `UpstreamError` (HTTP 502) instead of returning partial text.
