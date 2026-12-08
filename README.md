# TLF-RAG: ask better questions of a corpus the model doesn't know

A real situation ("my stock did this, the news says that, how should I think about it?") needs several pieces of context, and one search rarely finds them all. TLF-RAG has an LLM turn the situation into 3–5 search questions. It can also show the LLM a **tag map**: a list of the corpus's subjects, with how many passages carry each.

**What we found:**

- **Writing several questions helps a lot.** On 130 new situations, nDCG@10 rose from 0.565 with plain search to 0.657.
- **The tag map adds a small, statistically clear gain** (to 0.676) when the prompt says nothing about what the corpus contains.
- **The whole method gained more on a larger corpus.** With 8 times more passages, the gain over plain search grew from +0.111 to +0.172.

We expect it to help more again on collections that mix many subjects, but we have not tested that. Both corpora here are about markets and trading.

The public corpus is **11 books and documents about markets and speculation**: 7 public-domain classics (Le Bon, Mackay, Selden, Lefèvre, Wyckoff, Hamilton, Nelson) and 4 free investor-education and circular documents from India's market regulator and exchange (SEBI, NSE). The pipeline has dissected them into **1,576 passages** and **892 canonical tags** in 15 thematic groups, called lenses. See [data/SOURCES.md](data/SOURCES.md).

## How it works

```
situation ─► LLM writes 3–5 search questions  (generic prompt, plus the tag map if enabled)
          ─► each question runs its own dense search, top 30
          ─► the lists are merged by rank fusion, top 30 kept
          ─► rerank against the original situation ─► top 10
```

The base prompt never says what the corpus is about, so the only clues come from the map. Here is the same situation, about a small Indian stock, secret plans and Telegram tips, with and without it:

| | one of the questions written |
|---|---|
| no map | How do pump-and-dump schemes on Indian SME exchanges use social media tips, and what happens to retail holders' liquidity when SEBI acts? |
| with the map | How do insiders use tips and publicity to sell their shares to the public while small buyers rush in? |

These old books can answer the second question, not the first. The prompts are in [questions.py](app/modules/retrieval/questions.py).

`/ask` then answers from the passages found and cites each one as `[n]` (screenshot from an earlier version):

![A cited answer built from the retrieved sources](docs/screenshots/answer.png)

## Stack

- **FastAPI** in pure Python, with everything **in memory**: no database, no Redis. The index is a NumPy matrix plus a pure-Python BM25.
- **Voyage `voyage-4-large`** for embeddings (1024-d), with an optional **`rerank-2.5`** rerank step.
- **Claude API** (`claude-opus-5-5`) for search questions, answers, the tag taxonomy, eval gold questions and the eval judge. The ingest pipeline also uses it to dissect books into units and to describe figures.
- A single HTML page built with Tailwind and vanilla JS: type a question, pick a mode, and see the search questions, sources and a cited answer.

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
- `map` (the default), `tlf` and `/ask` also call Claude.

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

Measured on 2026-12-08 with `claude-opus-5-5`, `voyage-4-large` and `rerank-2.5`. Every version uses dense search, 30 candidates and the same rerank. Brackets are 95% intervals from a paired bootstrap over situations.

### Main test: 130 new situations, 1,576 passages

| version | nDCG@10 | angles covered | useful in top 10 |
|---|---|---|---|
| plain search | 0.565 | 49% | 83% |
| generic questions | 0.657 | 60% | 90% |
| **generic questions + tag map** | **0.676** | **64%** | **91%** |

| comparison | nDCG@10 | angles covered |
|---|---|---|
| **map vs no map** (the rule set in advance) | **+0.019** [+0.003, +0.034] | +0.035 [+0.004, +0.068] |
| questions vs plain search | +0.092 [+0.069, +0.116] | +0.119 [+0.075, +0.164] |
| questions + map vs plain search | +0.111 [+0.087, +0.134] | +0.154 [+0.110, +0.197] |

The rule was [written down before the run](data/eval/confirm/RULE.md): the map helps only if its interval is entirely above 0. The map did better in 72 situations and worse in 57, so it helps on average, not every time.

### Same situations, 8 times more passages

The same 130 situations, searched over a private corpus of 12,688 passages from 44 sources. It contains all 1,576 public passages. Most of it is copyrighted, so only the scores are published and this part cannot be reproduced from the repo.

| version | nDCG@10 | angles covered |
|---|---|---|
| plain search | 0.508 | 37% |
| generic questions | 0.652 | 52% |
| generic questions + that corpus's tag map (3,804 tags) | 0.680 | 57% |
| generic questions + the small corpus's tag map (892 tags) | 0.699 | 64% |

| gain in nDCG@10 | 1,576 passages | 12,688 passages | difference |
|---|---|---|---|
| questions vs plain search | +0.092 | +0.145 | +0.052 [+0.022, +0.084] |
| questions + own map vs plain search | +0.111 | +0.172 | +0.061 [+0.033, +0.090] |
| own map vs no map (rule set in advance) | +0.019 | +0.028 | +0.009 [−0.013, +0.030] |

- The map helps on the larger corpus too: +0.028 [+0.008, +0.048].
- We could **not** show that the map itself matters more as the corpus grows.
- The first two rows of the second table were checked after seeing the data, so treat them as a pattern to confirm.
- The smaller map scoring best does not show that short maps are better. It describes the books the situations were written from, which gives it an advantage.

### A mistake worth knowing about

Our first tests said the map added nothing. The "no map" prompt in those tests told the model it was searching "trading and market-psychology books", and that hint alone was worth +0.035 [+0.012, +0.058] nDCG@10 on the first 60 situations. If you test a corpus map, check that the prompt you compare against isn't already giving the subject away.

### How it is scored

- **Situations.** Claude writes each one from three passages with different themes, as one plain message a trader might send.
- **Grades.** Claude reads every passage that reached any version's top 10 and grades it 0, 1 or 2 for usefulness, and 0–2 for each of the three angles. Passages from all versions are mixed and shuffled.
- **nDCG@10.** Are the most useful passages at the top? Gain is 2^grade − 1, discounted by rank, relative to the best possible top 10.
- **Angles covered.** The share of the three angles with at least one passage graded 2 in the top 10.
- **Runs.** Question writing varies, so it runs 3 times per situation and the scores are averaged.

### Limits

- **Claude wrote the situations and the search questions, and graded the results.** No person or other model has checked the grades yet, so the scores may favour Claude's questions.
- **Claude has probably read these books.** The map may matter more on private documents. That is untested.
- **The situations come from the small corpus**, which favours its passages in the larger one.
- **This measures retrieval, not answers.** In an earlier blind comparison, better retrieval did not clearly lead to better answers.

### Reproducing

```bash
python -m scripts.score_confirm           # re-scores the main test from committed data, no API keys
```

The situations, questions, rankings and grades are in `data/eval/confirm/`. The app's current defaults are the topic map and hybrid search. To run the tested setup, add `MAP_TERMS=tags` and `MAP_SEARCH=dense` to `.env`. The Claude calls were run through the Claude Code CLI on the same model.

Earlier experiments, including lens fusion, hybrid search and the topic map, are in [docs/EVAL.md](docs/EVAL.md) and [docs/history/](docs/history/).

## Layout

```
app/
  core/            settings, response envelope, exceptions, middleware, rate limit
  integrations/    llm/ (Claude client), embeddings/ (Voyage embed + rerank, disk cache)
  modules/
    corpus/        units + catalog store, /books, /units; ingest/ (book → chapters → passages → units)
    tags/          the 15 lenses, vocabulary normalisation, LLM taxonomy
    retrieval/     index, bm25, questions (search questions + tag map), frame + lens_fusion (older tlf mode), fusion (weighted RRF), service, /search
    answer/        cited answers, /ask
    eval/          multi-facet set, gold set, scenarios, judges, metrics, harnesses, viewer
  web/             index.html + app.js
scripts/           build_index, build_tags, build_topics, run_eval, score_confirm, build_viewer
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
