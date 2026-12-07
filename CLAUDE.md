# TLF-RAG: working guide

Tag-guided Lens Fusion for RAG over an open corpus of books on markets and speculation. It runs as a FastAPI app in pure Python, with everything in memory: no database, no Redis. Voyage provides embeddings and rerank; Claude handles framing, answers, the taxonomy, the eval and ingest.

## Commands

```bash
pip install -r requirements-dev.txt     # + requirements-ingest.txt to re-run ingest
python -m app                           # serve on :8000 (builds/loads the index at start-up)
pytest -q                               # offline: fake Voyage + fake Claude, no keys needed
lint-imports                            # layer contract; must pass before every commit
python -m scripts.build_index           # embed units + tags (cached), save data/index/ (committed)
python -m scripts.build_tags --llm      # rebuild the tag vocabulary + lenses
python -m scripts.run_eval --multifacet # context retrieval + scenarios + gold set -> docs/EVAL.md
python -m scripts.build_viewer          # docs/eval_viewer.html from the cached multi-facet eval
python -m app.modules.corpus.ingest.cli list|run|figures|dissect|status
```

## Layers

```
app.main                   entry point: app factory, lifespan (loads the index), routers, /health, the page
app.modules.eval           multi-facet set, gold set, scenarios, judge, metrics, harnesses, viewer   (offline measurement)
app.modules.answer         cited answers over retrieval
app.modules.retrieval      index, bm25, questions (map mode), frame + lens_fusion (tlf mode), fusion, service
app.modules.tags           lenses, vocabulary, normalisation, taxonomy
app.modules.corpus         unit + catalog store; ingest/ (offline book pipeline)
app.integrations           llm/ (Claude), embeddings/ (Voyage)
app.core                   settings, responses, exceptions, middleware, rate_limit, logging
```

A layer may import the layers below it, never the ones above. `.importlinter` enforces this. Never add a function-local import to dodge a cycle; move the shared piece lower instead.

## Where does X go?

| You are adding… | Put it in |
|---|---|
| An HTTP endpoint | `app/modules/<m>/api/<action>.py`, one endpoint per file with its request/response schemas in the same file, included by the module's `router.py` |
| Logic shared by endpoints, scripts or other modules | a named logic file in the module (`service.py`, `lens_fusion.py`, …) |
| A call to an external API | `app/integrations/<system>/` |
| A new retrieval mode | `retrieval/service.py` (`MODES` + one branch). Add it to the eval variants in `eval/harness.py` and `eval/multifacet_harness.py` |
| A lens | `tags/lenses.py`, then rebuild the tags (`build_tags --llm`) and the index |
| A book | its file in `data/raw/<licence>/` plus an entry in `data/catalog.yaml`; then run ingest `run`, `dissect`, `build_tags` and `build_index`. **Open licences only.** Record it in `data/SOURCES.md` |
| An offline job | `scripts/<name>.py`, run as `python -m scripts.<name>` |
| Framework plumbing | `app/core/` |
| A test | `tests/<area>/test_*.py`. A new folder needs an empty `__init__.py`. Use the fakes in `tests/conftest.py`; tests never call a real API |

## Rules

- **Response envelope.** Every `/api` endpoint returns `success_response(...)` (`ApiSuccess`). Errors are raised as `AppError` subclasses (`NotFoundError`, `UpstreamError`, `NotReadyError`) and rendered as `ApiError`. Never return a raw dict from `/api`.
- **State lives on `app.state`.** That covers the index, the services and the settings. Endpoints reach them through the `_deps.py` dependency in their module, never through globals.
- **Claude calls go through `app.integrations.llm`.** Use `AsyncLLM.json(prompt, schema)` for structured output and `.text(...)` for prose. Set the effort per call site through settings (`frame_effort`, `answer_effort`, `judge_effort`). Do not create `anthropic.Anthropic()` clients anywhere else.
- **Embeddings go through `Voyage.embed`.** It owns the disk cache. The cache key covers the raw text, so do not strip or otherwise normalise unit content before embedding it.
- **Retrieval parameters live in `Settings`** (pool, k_rrf, tilt, enrich, dedup, k_tags). Change a default only together with an eval run that justifies it, and update `docs/EVAL.md`.
- **Corpus licence.** Commit only public-domain or explicitly free texts. Official PDFs are not redistributed; only their units are committed. Copyrighted text, units, embeddings and gold questions never enter the repo.
- **Secrets.** Keys go only in `.env`, which is gitignored. Never log or print them.
- Input limits: `max_query_chars`, plus a per-IP rate limit (`rate_limit_per_minute`, where 0 means off) on `/search` and `/ask`.

## Code style

- Imports go in three groups: stdlib, third-party, `app.*`. Use `from __future__ import annotations` in logic files.
- Files are lowercase_with_underscores. Endpoint files are named for the action (`search.py`, `ask.py`).
- Tests patch names where they are looked up (`monkeypatch.setattr(module, "Name", ...)`).

## Git commits

- **Never** add `Co-Authored-By: Claude` or any Claude/Anthropic authorship attribution to commit messages.
- Commits reflect only the human author.
