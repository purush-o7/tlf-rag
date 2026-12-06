# TLF-RAG: Tag-guided Lens Fusion for RAG

TLF-RAG builds a deduplicated tag vocabulary over the corpus and groups the tags into thematic lenses. For each question, an LLM writes a lens-specific query, and the per-lens results are fused with weighted rank fusion.

| Part | What it means |
|---|---|
| **Tag-guided** | Every concept unit carries tags. A normalisation pass merges near-duplicate tags into one canonical vocabulary, and each canonical tag belongs to one lens. Each lens query is pulled toward the corpus's own nearest in-lens tags. |
| **Lens** | 15 thematic views of the corpus (crowd psychology, risk, options, trend framework, …). An LLM picks the lenses that matter for a question, writes a short phrase for each and weighs it 1–5. |
| **Fusion** | Each lens retrieves its own pool. Weighted reciprocal-rank fusion merges the pools, so the answer draws on several angles instead of one embedding neighbourhood. |

The corpus is **11 openly licensed books and documents about markets and speculation**: 7 public-domain classics (Le Bon, Mackay, Selden, Lefèvre, Wyckoff, Hamilton, Nelson) and 4 free investor-education and circular documents from India's market regulator and exchange (SEBI, NSE). The pipeline has dissected them into **1,576 concept units** and **892 canonical tags** across 15 lenses. See [data/SOURCES.md](data/SOURCES.md).

## Stack

- **FastAPI** in pure Python, with everything **in memory**: no database, no Redis. The index is a NumPy matrix plus a pure-Python BM25.
- **Voyage `voyage-4-large`** for embeddings (1024-d), with an optional **`rerank-2.5`** rerank step.
- **Claude API** (`claude-opus-5-5`) for lens framing, answers, the tag taxonomy, eval gold questions and the eval judge. The ingest pipeline also uses it to dissect books into units and to describe figures.
- A single HTML page built with Tailwind and vanilla JS: type a question, pick a mode, and see the lenses, sources and a cited answer.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # set ANTHROPIC_API_KEY and VOYAGE_API_KEY
python -m scripts.build_index # embeds 1,576 units + tags once (cached under data/cache)
python -m app                 # http://localhost:8000
```

If you skip `build_index`, the first start builds the index instead. Building it is the only step that embeds the corpus, which costs a few cents of Voyage usage, once. After that, `bm25` makes no API calls, `dense`/`hybrid` embed only the query, and `tlf` and `/ask` also call Claude.

## API

All responses use the `{success, message, data}` envelope. Errors come back as `{success: false, message, code}`.

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/search` | `{query, mode: tlf\|hybrid\|dense\|bm25, k, rerank}` returns ranked units, plus a per-lens trace for `tlf` |
| `POST` | `/api/ask` | `{question, mode, k, rerank}` returns a Claude answer that cites sources as `[n]`, plus the sources |
| `GET` | `/api/books` | the corpus catalog with unit counts |
| `GET` | `/api/units/{id}` | one concept unit |
| `GET` | `/api/lenses` | the 15 lenses |
| `GET` | `/health` | `healthy` with index counts, or `degraded` with the build error |

Interactive docs are served at `/docs`.

## Measuring it

```bash
python -m scripts.run_eval            # writes docs/EVAL.md and data/eval/results.json
```

The eval has two parts:

1. **Gold set:** Claude writes one question per sampled unit, stratified across books, and that unit is the relevant answer. The eval then measures Recall@k, MRR and nDCG@10 for each mode (bm25, dense, hybrid, tlf without tag enrichment, tlf, and each of those with rerank), with bootstrap 95% CIs and p50/p95 latency.
2. **Scenarios:** 38 situational questions where the right material is a *concept* rather than a passage. An LLM judge grades whether the top-k covered the expected concepts.

Lens framings are cached in `data/eval/framings.json`, so re-running the eval does not re-pay for them. The results live in [docs/EVAL.md](docs/EVAL.md).

## Layout

```
app/
  core/            settings, response envelope, exceptions, middleware, rate limit
  integrations/    llm/ (Claude client), embeddings/ (Voyage embed + rerank, disk cache)
  modules/
    corpus/        units + catalog store, /books, /units; ingest/ (book → chapters → passages → units)
    tags/          the 15 lenses, vocabulary normalisation, LLM taxonomy
    retrieval/     index, bm25, frame (LLM lens framing), lens_fusion, fusion (weighted RRF), service, /search
    answer/        cited answers, /ask
    eval/          gold set, scenarios, judge, metrics, harness
  web/             index.html + app.js
scripts/           build_index, build_tags, run_eval
tests/             pytest, offline (fake Voyage + fake Claude)
data/              catalog.yaml, raw/ (public-domain texts), processed/ (units), tags/
docs/              PIPELINE.md, EVAL.md, history/
```

`lint-imports` enforces the layering: `main > eval > answer > retrieval > tags > corpus > integrations > core`.

```bash
pytest -q && lint-imports
```

## Provenance

TLF-RAG was extracted from a larger private project. The early commit history was reconstructed from that project, keeping only the parts that belong here: the book pipeline, the retrieval testbed and the RAG design notes, which now live in `docs/history/`. The data was filtered down to the openly licensed corpus.

Nothing here is financial advice. The books are historical and educational texts.
