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

1. **Multi-facet questions (the main test).** There are 60 questions, each one message a trader might send, such as "Infosys is down 11% on the tariff news and every strategist on TV says something different. How should I think about this?". Each is built from three passages in different lenses, so a full answer needs all three angles. Every method gets the same single question.
   - Retrieval is graded against a pooled answer key: Claude grades the top 10 of every method 0/1/2 per angle.
   - The scores are α-nDCG@10 (it marks down repeating one angle), how many angles the top 10 covers, and whether all three are there.
   - Each method's top 8 then feed the `/ask` prompt. The answers are judged for angle coverage, groundedness and depth, plus a blind A/B preference run in both orders.
   - TLF is framed 3 times per question, and its scores are the mean of the 3 runs.
2. **Scenarios:** 38 situational questions. A judge grades whether the top 12 covered the expected concepts.
3. **Gold set (lookup):** one question per sampled unit, answered by that one unit. It measures finding a passage from a paraphrase, which a single dense query does best, and is not what TLF is for.

Every Claude call is cached in `data/eval/` and committed, so a re-run reproduces these numbers without paying again. Full results are in [docs/EVAL.md](docs/EVAL.md).

### Results (2026-12-06, `claude-opus-5-5`, 1,576 units)

TLF runs in two framing styles:
- **`tlf`** (blind) frames the question from the lens names and hints only.
- **`tlf-tags`** reads the knowledge map first: every tag in each lens, with its passage count. It then writes its search questions per lens in the corpus's own vocabulary (see [PIPELINE.md](docs/PIPELINE.md#4-query-tlf-retrieval)).

**Retrieval on multi-facet questions.** The table shows mean scores with 95% CIs. "Angles covered" is the share of a question's three angles that have a fully relevant passage in the top 10. "All 3 angles" is the share of questions where all three do.

| method | α-nDCG@10 | angles covered | all 3 angles |
|---|---|---|---|
| dense | 0.568 [0.530–0.609] | 0.461 | 0.083 |
| hybrid | 0.513 [0.474–0.550] | 0.417 | 0.067 |
| dense + rerank | 0.664 [0.626–0.702] | 0.617 | 0.267 |
| hybrid + rerank | 0.647 [0.605–0.686] | 0.517 | 0.117 |
| tlf (blind) | 0.570 [0.535–0.606] | 0.569 | 0.133 |
| tlf (blind) + rerank | 0.655 [0.615–0.692] | **0.661** | **0.322** |
| **tlf-tags** | 0.659 [0.628–0.690] | 0.631 | 0.244 |
| **tlf-tags + rerank** | **0.683** [0.649–0.718] | 0.644 | 0.289 |

**Answers to the same questions.** Answer coverage is the share of the angles each answer covers. A preference score of 0.5 is a tie; above 0.5 means the judge preferred the first method.

| method | answer coverage [95% CI] | grounded /5 | depth /5 |
|---|---|---|---|
| dense | 0.567 [0.522–0.611] | 4.25 | 3.03 |
| hybrid + rerank | 0.575 [0.533–0.617] | 4.23 | 3.07 |
| tlf (blind) | 0.539 [0.497–0.583] | 4.32 | 2.92 |
| tlf (blind) + rerank | **0.594** [0.550–0.636] | 4.30 | 3.00 |
| tlf-tags + rerank | 0.558 [0.522–0.600] | 4.25 | 3.00 |

| blind preference | score [95% CI] | won both orders / lost both / split |
|---|---|---|
| tlf-tags + rerank vs hybrid + rerank | 0.525 [0.417–0.642] | 26 / 23 / 11 |
| tlf-tags + rerank vs tlf (blind) + rerank | 0.550 [0.442–0.658] | 26 / 20 / 14 |
| tlf (blind) + rerank vs hybrid + rerank | 0.517 [0.408–0.617] | 22 / 20 / 18 |
| tlf (blind) vs hybrid + rerank | 0.367 [0.267–0.475] | 15 / 31 / 14 |

What the numbers say, as measured:

- **Showing Claude the tags works.**
  - Writing the search questions from the knowledge map lifts TLF's α-nDCG from 0.570 to 0.659 (+0.089, CI +0.052 to +0.127), and it covers more angles (+0.063).
  - Without any rerank, tlf-tags already matches the reranked baselines.
  - tlf-tags + rerank has the best α-nDCG of every method. It beats hybrid + rerank (+0.036, CI +0.005 to +0.066) and covers more angles than it (+0.128). Its lead over dense + rerank (+0.019) is not yet clear of the noise.
  - The precision of its top 10 rises to 0.90, against 0.80 for blind TLF.
- **The gain comes from the wording, not the tag list.** Turning off the list that ranks passages by their chosen tags changes α-nDCG by only 0.010, which is within the noise. Claude named only real tags (0% dropped), and it marks about 2.6 angles per question as not in the books.
- **Blind TLF + rerank still finds all three angles most often** (32% of questions, against 29% for tlf-tags + rerank). Its retrieval is wider, while tlf-tags' is more precise.
- **The answers are still statistically tied.**
  - tlf-tags + rerank's answers are preferred about as often as hybrid + rerank's (0.525) and blind TLF + rerank's (0.550). Neither result is clear of the noise.
  - Its answer coverage (0.558) is no higher, slightly below blind TLF + rerank (−0.036, CI −0.072 to +0.003).
  - Better retrieval is not yet turning into better answers. The answer step, which puts the top 8 into one flat prompt, is the next thing to test.
- **The vector tag enrichment in blind TLF hurts,** as on the gold set (+0.030 α-nDCG with it off). Trimming lenses does not help.
- **Lookup and scenarios were not re-run for tlf-tags.** Dense + rerank and hybrid + rerank lead single-passage lookup (MRR 0.971, against blind TLF's 0.395), and the scenarios are statistically tied.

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
