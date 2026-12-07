# TLF-RAG: Tag-guided Lens Fusion for RAG

TLF-RAG builds a deduplicated tag vocabulary over the corpus and groups the tags into thematic lenses. For each question, an LLM writes a lens-specific query, and the per-lens results are fused with weighted rank fusion.

| Part | What it means |
|---|---|
| **Tag-guided** | Every concept unit carries tags. A normalisation pass merges near-duplicate tags into one canonical vocabulary, and each canonical tag belongs to one lens. Each lens query is pulled toward the corpus's own nearest in-lens tags. |
| **Lens** | 15 thematic views of the corpus (crowd psychology, risk, options, trend framework, …). An LLM picks the lenses that matter for a question, writes a short phrase for each and weighs it 1–5. |
| **Fusion** | Each lens retrieves its own pool. Weighted reciprocal-rank fusion merges the pools, so the answer draws on several angles instead of one embedding neighbourhood. |

The corpus is **11 openly licensed books and documents about markets and speculation**: 7 public-domain classics (Le Bon, Mackay, Selden, Lefèvre, Wyckoff, Hamilton, Nelson) and 4 free investor-education and circular documents from India's market regulator and exchange (SEBI, NSE). The pipeline has dissected them into **1,576 concept units** and **892 canonical tags** across 15 lenses. See [data/SOURCES.md](data/SOURCES.md).

## What it looks like

**Search.** Asked one plain question, tag-aware TLF picks the lenses that matter and weighs them 1–5. For each lens it writes search questions in the corpus's own vocabulary, chosen from the tags it was shown (each with its passage count). It also lists what the books do not cover.

![TLF search: lenses, weights, per-lens questions and the tags each one used](docs/screenshots/search-framing.png)

**Cited answer.** `/ask` answers from the retrieved passages and cites each one as `[n]`. The full page with all ten sources is in [search-full.png](docs/screenshots/search-full.png).

![A cited answer built from the fused sources](docs/screenshots/answer.png)

**Eval viewer.** [docs/eval_viewer.html](docs/eval_viewer.html) shows each of the 60 eval questions with its three angles, how tlf-tags framed it, and the graded top 10 of any four methods side by side.

![Eval viewer: a question, its three angles and the tlf-tags framing](docs/screenshots/eval-viewer.png)

![Eval viewer: the graded top 10 of four methods side by side](docs/screenshots/eval-viewer-rankings.png)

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
python -m app                 # http://localhost:8000
```

The embedded index is committed in `data/index/` (`voyage-4-large`, 1,576 units and 892 tags, about 10 MB), so the app starts without embedding the corpus and loads it with no API keys at all.

- `bm25` makes no API calls.
- `dense` and `hybrid` embed only the query (Voyage).
- `tlf` and `/ask` also call Claude.

The saved index is used only while the unit ids, tag vocabulary and model still match. If you change the units or tags, run `python -m scripts.build_index` to re-embed (a few cents of Voyage usage, cached under `data/cache/`); otherwise the first start rebuilds it.

## API

All responses use the `{success, message, data}` envelope. Errors come back as `{success: false, message, code}`.

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/search` | `{query, mode: map\|tlf\|hybrid\|dense\|bm25, k, rerank}` (defaults `map`, rerank on) returns ranked units, plus the search questions for `map` or a per-lens trace for `tlf` |
| `POST` | `/api/ask` | `{question, mode, k, rerank}` returns a Claude answer that cites sources as `[n]`, plus the sources |
| `GET` | `/api/books` | the corpus catalog with unit counts |
| `GET` | `/api/units/{id}` | one concept unit |
| `GET` | `/api/lenses` | the 15 lenses |
| `GET` | `/health` | `healthy` with index counts, or `degraded` with the build error |

Interactive docs are served at `/docs`.

## Results

Measured on 2026-12-06 with `claude-opus-5-5` and `voyage-4-large`, over 1,576 units. TLF runs in two framing styles:

- **`tlf`** (blind) frames the question from the lens names and hints only.
- **`tlf-tags`** reads the knowledge map first: every tag in each lens, with its passage count. It then writes its search questions per lens in the corpus's own vocabulary (now `map` mode; see [PIPELINE.md](docs/PIPELINE.md#4-query-map-guided-search)).

### At a glance

| test | metric | best TLF | best baseline | verdict |
|---|---|---|---|---|
| Multi-facet retrieval | nDCG@10 | **0.724** tlf-tags + rerank | 0.675 dense + rerank | **TLF ahead**, +0.049 [+0.015, +0.085] |
| Multi-facet retrieval | α-nDCG@10 | **0.697** tlf-tags + rerank | 0.684 dense + rerank | tied, +0.013 [−0.012, +0.041] |
| Multi-facet retrieval | angles covered | **0.706** tlf + rerank | 0.667 dense + rerank | tied (tlf-tags + rerank: +0.033 [−0.024, +0.087]) |
| Multi-facet retrieval | P@10 ≥ 1 | **0.96** tlf-tags | 0.92 dense + rerank | TLF higher (no paired test) |
| Multi-facet answers (earlier run) | blind preference | 0.525 tlf-tags + rerank | hybrid + rerank | tied |
| Scenarios | judge relevance, 0–5 | 2.32 tlf | **2.47** hybrid + rerank | tied |
| Single-passage lookup | MRR@10 | 0.719 tlf + rerank | **0.971** dense + rerank | baseline ahead (not TLF's task) |

A verdict is "ahead" only when the 95% interval of the paired difference excludes 0.

### The three tests

| test | size | what it checks |
|---|---|---|
| **Multi-facet questions** (the main test) | 60 questions | One plain message a trader might send, built from three passages in three different lenses, so a full analysis needs all three angles. Every method gets the same single question. |
| **Scenarios** | 38 situations | A judge scores how relevant the top 12 are, 0–5. Written for an earlier, larger corpus, so low scores often mean the topic is not in these books. |
| **Lookup (gold set)** | 171 questions | Each is a paraphrase of one passage, and that passage is the only right answer. This is what a single dense query does best; it is not what TLF is for. |

### How the multi-facet answer key is built

1. Every method's top 10 for a question is pooled.
2. Claude reads each pooled passage in full and grades it twice over: **overall** usefulness to the question, 0/1/2 (aspects outside the three angles count), and **per angle**, 0/1/2 for each of the three.
3. A sample of 200 passages is graded a second time to check consistency. The overall grade matched exactly 77% of the time and was always within one (weighted kappa 0.73). The angle grades matched 87% of the time (kappa 0.81).

### The metrics

All are computed on each method's top 10 and averaged over the 60 questions.

| metric | question it answers | how it is computed |
|---|---|---|
| **nDCG@10** | Are these the most useful passages, best first? | Overall grade as gain 2^g − 1 (a 2 is worth three 1s), discounted by log2(rank + 1), divided by the best possible top 10 from the graded pool. |
| **α-nDCG@10** | Useful *and* spread across the three angles? | Like nDCG, but on the angle grades. Each time an angle is already covered higher up, its next gain is halved (α = 0.5), so ten passages on one angle score less than a mix. |
| **angles covered** | How many of the three angles does the top 10 reach? | Share of the 3 angles with at least one passage graded 2 on that angle. |
| **all 3 angles** | Does it reach every angle? | Share of questions where all three angles are covered. |
| **P@10 ≥ 1** | How much of the top 10 is useful at all? | Share of the top 10 with an overall grade of at least 1. |

Two rules keep the comparisons honest:

- **Framing variance.** TLF frames each question 3 times, and its scores are the mean of the 3 runs.
- **Confidence intervals.** Intervals are 95% bootstrap intervals over questions. Comparisons use paired bootstrap on per-question differences.

### Multi-facet retrieval

Means over 60 questions, with 95% CIs on nDCG@10:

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

**Paired differences** (same 60 questions, bootstrap 95% CIs). An interval that excludes 0 is a real difference at this sample size.

| comparison | nDCG@10 | α-nDCG@10 | angles covered |
|---|---|---|---|
| tlf-tags + rerank vs dense + rerank | **+0.049** [+0.015, +0.085] | +0.013 [−0.012, +0.041] | +0.033 [−0.024, +0.087] |
| tlf-tags + rerank vs hybrid + rerank | **+0.100** [+0.067, +0.134] | +0.028 [−0.002, +0.057] | **+0.106** [+0.041, +0.170] |
| tlf-tags vs tlf (blind) | **+0.116** [+0.085, +0.145] | **+0.083** [+0.046, +0.122] | **+0.065** [+0.009, +0.119] |
| tlf-tags vs tlf-tags without the tag list | +0.011 [−0.004, +0.027] | +0.008 [−0.011, +0.026] | +0.007 [−0.022, +0.037] |

**What this shows:**

- **tlf-tags + rerank finds the most useful passages.** It beats dense + rerank by +0.049 nDCG@10 and hybrid + rerank by +0.100.
- **Even without rerank, tlf-tags beats both reranked baselines on nDCG** (0.699, against 0.675 and 0.624). 96% of its top 10 is useful, the highest share of any method.
- **The knowledge map is what makes the difference.** Writing the search questions from the tags lifts TLF by +0.116 nDCG over blind framing. Ranking by the chosen tags adds nothing measurable (+0.011); the gain comes from the wording.
- **Angle coverage is close at the top.** Against dense + rerank, the gaps in angles covered and α-nDCG are within the noise. Against hybrid + rerank, tlf-tags + rerank covers clearly more (+0.106).

### Answers (earlier run)

Each method's top 8 went into the `/ask` prompt. A judge scored each answer's coverage of the three angles, and a blind judge picked the better of two answers in both orders. These were not re-run under the new grading.

| comparison | preference for the first | 95% CI |
|---|---|---|
| tlf-tags + rerank vs hybrid + rerank | 0.525 | 0.417–0.642 |
| tlf-tags + rerank vs tlf + rerank | 0.550 | 0.442–0.658 |
| tlf + rerank vs hybrid + rerank | 0.517 | 0.408–0.617 |

All three are statistically tied: better retrieval has not yet shown up as a clearly better answer.

### Scenarios and lookup

These were not run for tlf-tags.

| method | scenarios: relevance 0–5 | lookup: MRR@10 | lookup: R@10 |
|---|---|---|---|
| dense | 2.13 | 0.905 | 0.994 |
| hybrid | 2.08 | 0.773 | 0.959 |
| tlf | 2.32 | 0.395 | 0.637 |
| dense + rerank | — | **0.971** | **1.000** |
| hybrid + rerank | **2.47** | **0.971** | **1.000** |
| tlf + rerank | 2.29 | 0.719 | 0.737 |

The scenarios are statistically tied. On lookup, a single dense query wins, as expected: TLF spreads its top 10 across angles, so the one paraphrased passage gets less room.

### Reproducing

```bash
python -m scripts.run_eval --multifacet   # writes docs/EVAL.md and data/eval/results.json
python -m scripts.build_viewer            # rebuilds docs/eval_viewer.html from the cache
```

Every Claude call is cached in `data/eval/` and committed, so a re-run reproduces these numbers without paying again. The full tables, per-axis and per-book breakdowns, and cost are in [docs/EVAL.md](docs/EVAL.md). These numbers were produced with the Claude calls (question writing, framing, answers, judges) run through the Claude Code CLI on the same model; `docs/EVAL.md` records this.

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
    eval/          multi-facet set, gold set, scenarios, judges, metrics, harnesses, viewer
  web/             index.html + app.js
scripts/           build_index, build_tags, run_eval, build_viewer
tests/             pytest, offline (fake Voyage + fake Claude)
data/              catalog.yaml, raw/ (public-domain texts), processed/ (units), tags/
docs/              PIPELINE.md, EVAL.md, eval_viewer.html, screenshots/, history/
```

`lint-imports` enforces the layering: `main > eval > answer > retrieval > tags > corpus > integrations > core`.

```bash
pytest -q && lint-imports
```

## Provenance

TLF-RAG was extracted from a larger private project. The early commit history was reconstructed from that project, keeping only the parts that belong here: the book pipeline, the retrieval testbed and the RAG design notes, which now live in `docs/history/`. The data was filtered down to the openly licensed corpus.

Nothing here is financial advice. The books are historical and educational texts.

The seven books are in the public domain. The four NSE and SEBI documents are not: they are quoted in short, credited excerpts for non-commercial research and education, NSE and SEBI keep all rights, and their PDFs are not included. This project is not affiliated with either. Rights holders can ask for any text to be removed by opening an issue; see [data/SOURCES.md](data/SOURCES.md#rights-and-removal).
