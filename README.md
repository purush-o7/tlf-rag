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
python -m scripts.run_eval --multifacet   # writes docs/EVAL.md and data/eval/results.json
```

TLF claims one thing: asked one plain question, it gathers what a full analysis needs from several angles, where a basic RAG retrieves once on the question's wording. The eval tests that claim first.

1. **Multi-facet questions (the main test).** There are 60 questions, each one message a trader might send, such as "Infosys is down 11% on the tariff news and every strategist on TV says something different. How should I think about this?". Each is built from three passages in different lenses, so a full analysis needs all three angles. Every method gets the same single question.
   - **The answer key.** The top 10 of every method are pooled. Claude reads each pooled passage in full and grades it 0/1/2 for overall usefulness to the question (aspects outside the three angles count) and 0/1/2 for each angle. A sample of 200 passages is graded twice to check that the grades are consistent.
   - **The scores.**
     - **nDCG@10**: are these the most relevant passages, best first?
     - **α-nDCG@10**: relevance plus spread across the three angles.
     - **Angles covered** and **all 3**: how many of the three angles the top 10 covers.
     - **P@10**: the share of the top 10 that is useful.
   - **Framing variance.** TLF is framed 3 times per question, and its scores are the mean of the 3 runs.
   - **Viewer.** [docs/eval_viewer.html](docs/eval_viewer.html) shows every question with each method's top 10 and every grade. Open it locally, for example with `python -m http.server -d docs`.
2. **Scenarios:** 38 situational questions. A judge grades whether the top 12 covered the expected concepts.
3. **Gold set (lookup):** one question per sampled unit, answered by that one unit. It measures finding a passage from a paraphrase, which a single dense query does best, and is not what TLF is for.

Every Claude call is cached in `data/eval/` and committed, so a re-run reproduces these numbers without paying again. Full results are in [docs/EVAL.md](docs/EVAL.md).

### Results (2026-12-06, `claude-opus-5-5`, 1,576 units)

TLF runs in two framing styles:
- **`tlf`** (blind) frames the question from the lens names and hints only.
- **`tlf-tags`** reads the knowledge map first: every tag in each lens, with its passage count. It then writes its search questions per lens in the corpus's own vocabulary (see [PIPELINE.md](docs/PIPELINE.md#4-query-tlf-retrieval)).

**Retrieval on multi-facet questions** (means over 60 questions, with 95% CIs):

| method | nDCG@10 | α-nDCG@10 | angles covered | all 3 angles | P@10 ≥ 1 |
|---|---|---|---|---|---|
| bm25 | 0.223 | 0.327 | 0.178 | 0.017 | 0.47 |
| dense | 0.590 [0.552–0.627] | 0.650 | 0.578 | 0.183 | 0.89 |
| hybrid | 0.451 [0.419–0.486] | 0.547 | 0.483 | 0.100 | 0.76 |
| dense + rerank | 0.675 [0.635–0.713] | 0.684 | 0.667 | 0.367 | 0.92 |
| hybrid + rerank | 0.624 [0.589–0.660] | 0.669 | 0.594 | 0.217 | 0.86 |
| tlf (blind) | 0.584 [0.547–0.621] | 0.599 | 0.593 | 0.178 | 0.86 |
| tlf (blind) + rerank | 0.686 [0.642–0.726] | 0.662 | **0.706** | **0.372** | 0.91 |
| **tlf-tags** | 0.699 [0.668–0.730] | 0.682 | 0.657 | 0.322 | **0.96** |
| **tlf-tags + rerank** | **0.724** [0.685–0.761] | **0.697** | 0.700 | 0.356 | 0.95 |

The paired differences below are per-question differences on the same 60 questions, with bootstrap 95% CIs. An interval that excludes 0 is a real difference at this sample size.

| comparison | nDCG@10 | α-nDCG@10 | angles covered |
|---|---|---|---|
| tlf-tags + rerank vs dense + rerank | **+0.049** [+0.015, +0.085] | +0.013 [−0.012, +0.041] | +0.033 [−0.024, +0.087] |
| tlf-tags + rerank vs hybrid + rerank | **+0.100** [+0.067, +0.134] | +0.028 [−0.002, +0.057] | **+0.106** [+0.041, +0.170] |
| tlf-tags vs tlf (blind) | **+0.116** [+0.085, +0.145] | **+0.083** [+0.046, +0.122] | **+0.065** [+0.009, +0.119] |
| tlf-tags vs tlf-tags without the tag list | +0.011 [−0.004, +0.027] | +0.008 [−0.011, +0.026] | +0.007 [−0.022, +0.037] |

What the numbers say, as measured:

- **tlf-tags + rerank retrieves the most relevant passages of any method.** On nDCG@10 it beats the strongest baseline, dense + rerank, by +0.049, and hybrid + rerank by +0.100. Both intervals exclude 0.
- **Without any rerank, tlf-tags already beats both reranked baselines on nDCG.** It is at 0.699, against 0.675 and 0.624. 96% of its top 10 is useful, the highest share of any method.
- **The knowledge map is what makes the difference.** Writing the search questions from the tags lifts TLF by +0.116 nDCG and +0.083 α-nDCG over blind framing. The tag list adds nothing measurable (+0.011); the gain comes from the wording.
- **Angle coverage is close between the top methods.**
  - Blind TLF + rerank covers the most angles (0.706), tlf-tags + rerank 0.700, dense + rerank 0.667.
  - Against dense + rerank, the gaps in angle coverage and α-nDCG are within the noise. Against hybrid + rerank, tlf-tags + rerank covers clearly more (+0.106).
- **The grades are consistent.** On a second grading of 200 passages, the overall grade matched exactly 77% of the time and was always within one, a weighted kappa of 0.73. The angle grades matched 87% of the time, a kappa of 0.81.
- **The answer-level results come from the earlier run and are unchanged.** Answers from tlf-tags + rerank and from hybrid + rerank were preferred about equally often (0.525). Answers were not re-run under the new grading.
- **Lookup and scenarios are unchanged and were not run for tlf-tags.** Dense + rerank and hybrid + rerank lead single-passage lookup (MRR 0.971, against blind TLF's 0.395). The scenarios are statistically tied.

These numbers were produced with the Claude calls (question writing, framing, answers, judges) run through the Claude Code CLI on the same model. `docs/EVAL.md` records this.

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

The seven books are in the public domain. The four NSE and SEBI documents are not: they are quoted in short, credited excerpts for non-commercial research and education, NSE and SEBI keep all rights, and their PDFs are not included. This project is not affiliated with either. Rights holders can ask for any text to be removed by opening an issue; see [data/SOURCES.md](data/SOURCES.md#rights-and-removal).
