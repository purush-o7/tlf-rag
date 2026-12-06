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

Voyage vectors are cached per text under `data/cache/embeddings/`, keyed by `sha256(provider, model, input_type, text)`. The built matrices are saved to `data/index/`, and the saved copy is used only while the unit ids, model and vocabulary still match.

## 4. Query: TLF retrieval

Code: `retrieval/frame.py`, `retrieval/lens_fusion.py`, `retrieval/fusion.py`, `retrieval/service.py`.

```
question ──► FRAME (Claude, JSON schema)        {lens: {phrase, weight 1–5}} for the 2–5 relevant lenses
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

Code: `app/modules/eval/`. Script: `python -m scripts.run_eval`. Results: [EVAL.md](EVAL.md).

- **Gold set:** 160 units are sampled, stratified so each book has at least 5. Claude writes one question per unit that only that unit answers. The metrics are Recall@1/5/10, MRR and nDCG@10, with bootstrap 95% CIs and p50/p95 latency.
- **Ablations:** `tlf (no tag enrichment)` sets enrich=0, which isolates what the tag vocabulary adds over plain per-lens phrasing.
- **Scenarios:** 38 situational questions, each with expected concepts. A Claude judge grades whether the top-10 covers them. A corpus-coverage check flags expectations that the corpus cannot meet.

## Claude API usage

| Call | Effort | Output |
|---|---|---|
| FRAME | low | JSON schema (lens enum) |
| Answer | medium | text |
| Judge, gold questions, taxonomy | low | JSON schema |
| Dissect, figure descriptions (ingest) | n/a | text |

Every call goes to `claude-opus-5-5` with adaptive thinking. Server-side fallbacks are on by default (`LLM_FALLBACKS`). A refusal raises `UpstreamError` (HTTP 502) instead of returning partial text.
