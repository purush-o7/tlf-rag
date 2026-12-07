"""Run the retrieval variants over the goldset and the scenarios, and write the report.

Framings (the LLM's lens phrases per query) are cached in `data/eval/framings.json`, so a re-run
scores retrieval changes without re-calling the LLM and without the framing's run-to-run variance.
Latency for `tlf` variants therefore excludes the framing call; the report gives that separately.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from app.core.settings import Settings
from app.modules.eval.judge import corpus_blobs, corpus_hits, judge
from app.modules.eval.metrics import bootstrap_ci, reciprocal_rank, summarize
from app.modules.eval.scenarios import SCENARIOS
from app.modules.retrieval.frame import frame
from app.modules.retrieval.questions import write_questions
from app.modules.retrieval.service import RetrievalService


@dataclass
class Variant:
    name: str
    mode: str
    rerank: bool = False
    overrides: dict | None = None      # settings overrides, e.g. {"enrich": 0.0} for the ablation


GOLDSET_VARIANTS = [
    Variant("bm25", "bm25"),
    Variant("dense", "dense"),
    Variant("hybrid", "hybrid"),
    Variant("tlf (no tag enrichment)", "tlf", overrides={"enrich": 0.0}),
    Variant("tlf", "tlf"),
    Variant("dense + rerank", "dense", rerank=True),
    Variant("hybrid + rerank", "hybrid", rerank=True),
    Variant("tlf + rerank", "tlf", rerank=True),
]

SCENARIO_VARIANTS = [
    Variant("dense", "dense"),
    Variant("hybrid", "hybrid"),
    Variant("tlf", "tlf"),
    Variant("hybrid + rerank", "hybrid", rerank=True),
    Variant("tlf + rerank", "tlf", rerank=True),
]


class FramingCache:
    """tlf framings per query, on disk."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}
        self.frame_ms: list[float] = []

    async def get(self, query: str, svc: RetrievalService) -> dict:
        if query not in self.data:
            t = time.perf_counter()
            self.data[query] = await frame(query, svc.llm, svc.s.frame_effort)
            self.frame_ms.append((time.perf_counter() - t) * 1000)
        return self.data[query]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True, ensure_ascii=False))


class PlanCache(FramingCache):
    """`map` mode search questions per query, on disk. `guided=False` caches the no-map ablation;
    `terms` is the map layer the questions were written with ("tags" or "topics")."""

    def __init__(self, path: Path, *, guided: bool = True, terms: str = "tags"):
        super().__init__(path)
        self.guided = guided
        self.terms = terms

    async def get(self, query: str, svc: RetrievalService) -> dict:
        if query not in self.data:
            t = time.perf_counter()
            self.data[query] = await write_questions(query, svc.index, svc.llm, svc.s.frame_effort,
                                                     guided=self.guided, terms=self.terms)
            self.frame_ms.append((time.perf_counter() - t) * 1000)
        return self.data[query]


def service_for(base: RetrievalService, v: Variant) -> RetrievalService:
    if not v.overrides:
        return base
    return RetrievalService(base.index, base.voyage, base.llm, base.s.model_copy(update=v.overrides))


async def prepare_framings(base: RetrievalService, queries: list[str], cache: FramingCache,
                           concurrency: int = 6, log=print) -> None:
    sem = asyncio.Semaphore(concurrency)
    todo = [q for q in dict.fromkeys(queries) if q not in cache.data]
    log(f"framing {len(todo)} queries ({len(queries) - len(todo)} cached)")

    async def one(q):
        async with sem:
            await cache.get(q, base)

    await asyncio.gather(*(one(q) for q in todo))
    cache.save()
    # warm the query embeddings so per-query latency is retrieval, not first-time Voyage calls
    if isinstance(cache, PlanCache):
        texts = [x["question"] for q in queries for x in cache.data.get(q, {}).get("questions", [])]
    else:
        texts = [d["phrase"] for q in queries for d in cache.data.get(q, {}).values()]
    await base.voyage.embed(texts + list(dict.fromkeys(queries)), input_type="query")


async def run_goldset(base: RetrievalService, goldset: list[dict], cache: FramingCache,
                      variants=GOLDSET_VARIANTS, k: int = 10, log=print) -> dict:
    ids = [u.id for u in base.index.units]
    out = {}
    for v in variants:
        svc = service_for(base, v)
        rows = []
        for g in goldset:
            fr = cache.data.get(g["question"]) if v.mode == "tlf" else None
            t = time.perf_counter()
            r = await svc.search(g["question"], mode=v.mode, k=k, rerank=v.rerank, framing=fr)
            ms = (time.perf_counter() - t) * 1000
            rows.append({"ranked": [ids[h.row] for h in r.hits], "relevant": set(g["relevant"]),
                         "ms": ms, "book": g.get("book", "")})
        s = summarize(rows)
        s["mrr_ci"] = bootstrap_ci([reciprocal_rank(r["ranked"], r["relevant"]) for r in rows])
        by_book: dict[str, list] = defaultdict(list)
        for r in rows:
            by_book[r["book"]].append(r)
        s["by_book_mrr"] = {b: round(statistics.fmean(reciprocal_rank(x["ranked"], x["relevant"])
                                                      for x in rs), 3) for b, rs in by_book.items()}
        out[v.name] = s
        log(f"  {v.name:26} R@1 {s['recall@1']:.3f}  R@10 {s['recall@10']:.3f}  "
            f"MRR {s['mrr@10']:.3f}  nDCG {s['ndcg@10']:.3f}  p50 {s['p50_ms']:.0f}ms")
    return out


async def run_scenarios(base: RetrievalService, cache: FramingCache, variants=SCENARIO_VARIANTS,
                        k: int = 12, concurrency: int = 6, log=print) -> dict:
    blobs = corpus_blobs(base.index.units)
    sem = asyncio.Semaphore(concurrency)
    results: dict[str, list[dict]] = {}
    for v in variants:
        svc = service_for(base, v)

        async def one(sc):
            fr = cache.data.get(sc["situation"]) if v.mode == "tlf" else None
            r = await svc.search(sc["situation"], mode=v.mode, k=k, rerank=v.rerank, framing=fr)
            units = [base.index.units[h.row] for h in r.hits]
            async with sem:
                j = await judge(sc["situation"], sc["expect"], units, base.llm, base.s.judge_effort)
            missing = [{"concept": m, "corpus_hits": (n := corpus_hits(blobs, m)),
                        "gap": "retrieval" if n >= 2 else "corpus"} for m in j["missing"]]
            return {"id": sc["id"], "axis": sc["axis"], "relevance": j["relevance"],
                    "covered": j["covered"], "missing": missing, "note": j["note"],
                    "top": [u.concept or u.title for u in units[:6]]}

        results[v.name] = await asyncio.gather(*(one(sc) for sc in SCENARIOS))
        rel = [r["relevance"] for r in results[v.name]]
        log(f"  {v.name:26} mean relevance {statistics.fmean(rel):.2f}/5")
    return results


def _f(x: float) -> str:
    return f"{x:.3f}"


def _gold_section(num: int, goldset_n: int, gold: dict, frame_ms: list[float]) -> list[str]:
    L = [f"## {num}. Single-unit lookup (goldset)", "",
         f"{goldset_n} questions, one per sampled unit, written by the LLM without the unit's wording "
         "(`app/modules/eval/goldset.py`). The answer is that one unit, so strict recall is a lower "
         "bound: a near-duplicate unit from another book counts as a miss. This tests finding one "
         "passage from a paraphrase of it, where a single dense query is at its best; it is not the "
         "task TLF is built for.", "",
         "| variant | R@1 | R@5 | R@10 | MRR@10 | MRR 95% CI | nDCG@10 | p50 ms | p95 ms |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, s in gold.items():
        lo, hi = s["mrr_ci"]
        L.append(f"| {name} | {_f(s['recall@1'])} | {_f(s['recall@5'])} | {_f(s['recall@10'])} | "
                 f"{_f(s['mrr@10'])} | {lo:.3f}–{hi:.3f} | {_f(s['ndcg@10'])} | {s['p50_ms']:.0f} | "
                 f"{s['p95_ms']:.0f} |")
    if frame_ms:
        fm = sorted(frame_ms)
        L += ["", f"`tlf` latency above excludes the framing call (cached). Framing itself: "
                  f"p50 {fm[len(fm)//2]/1000:.1f}s, p95 {fm[min(len(fm)-1, int(len(fm)*0.95))]/1000:.1f}s "
                  f"over {len(fm)} calls."]
    books = sorted({b for s in gold.values() for b in s["by_book_mrr"]})
    names = list(gold)
    L += ["", "### MRR@10 by book", "", "| book | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names)]
    for b in books:
        L.append(f"| {b} | " + " | ".join(f"{gold[n]['by_book_mrr'].get(b, 0):.3f}" for n in names) + " |")
    return L


def _scenario_section(num: int, scen: dict) -> list[str]:
    L = [f"## {num}. Scenarios (LLM judge)", "",
         f"{len(SCENARIOS)} plain-language market situations (`app/modules/eval/scenarios.py`). The "
         "judge scores each retrieved set (top 12) 0-5. The scenarios were written for a 44-book "
         "corpus with chart, candlestick, options and futures books, so low scores on those axes "
         "mostly measure what the open corpus lacks.", "",
         "| variant | mean relevance | 95% CI |", "|---|---|---|"]
    for name, rs in scen.items():
        rel = [r["relevance"] for r in rs]
        lo, hi = bootstrap_ci([float(x) for x in rel])
        L.append(f"| {name} | {statistics.fmean(rel):.2f} | {lo:.2f}–{hi:.2f} |")
    axes = sorted({r["axis"] for r in next(iter(scen.values()))})
    names = list(scen)
    L += ["", "### Mean relevance by axis", "", "| axis | n | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
    for a in axes:
        n = sum(1 for r in next(iter(scen.values())) if r["axis"] == a)
        cells = [f"{statistics.fmean(r['relevance'] for r in scen[x] if r['axis'] == a):.2f}"
                 for x in names]
        L.append(f"| {a} | {n} | " + " | ".join(cells) + " |")
    best = max(scen, key=lambda n: statistics.fmean(r["relevance"] for r in scen[n]))
    gaps: dict[str, dict[str, list]] = {"corpus": defaultdict(list), "retrieval": defaultdict(list)}
    for r in scen[best]:
        for m in r["missing"]:
            gaps[m["gap"]][m["concept"].lower()].append(r["id"])
    L += ["", f"### Gaps under `{best}`", "",
          "Corpus gaps (the concept is not in the books): "
          + ", ".join(f"{c} ({len(ids)})" for c, ids in
                      sorted(gaps["corpus"].items(), key=lambda kv: -len(kv[1]))[:25]) + ".", "",
          "Retrieval gaps (in the books, not surfaced): "
          + (", ".join(f"{c} ({len(ids)})" for c, ids in
                       sorted(gaps["retrieval"].items(), key=lambda kv: -len(kv[1]))[:25]) or "none")
          + "."]
    return L


def report(settings: Settings, corpus: dict, goldset_n: int, gold: dict, scen: dict | None,
           frame_ms: list[float], cost: dict, multifacet: list[str] | None = None,
           usage_log: list[dict] | None = None) -> str:
    """Leads with context retrieval (the multi-facet questions), then the scenarios, then single-unit
    lookup. `multifacet` is the markdown from `multifacet_harness.report_sections`."""
    L = ["# Evaluation", "",
         f"Corpus: {corpus['books']} books, {corpus['units']:,} concept units, {corpus['tags']} canonical "
         f"tags. Embeddings `{settings.embed_model}`, reranker `{settings.rerank_model}`, "
         f"LLM `{settings.llm_model}` (framing effort `{settings.frame_effort}`, judge effort "
         f"`{settings.judge_effort}`, answer effort `{settings.answer_effort}`).", "",
         "Reproduce: `python -m scripts.run_eval --multifacet`. Questions, search questions, framings and "
         "grades are cached in `data/eval/`, so a re-run only re-scores.", ""]
    num = 1
    if multifacet:
        L += multifacet + [""]
        num += sum(1 for line in multifacet if line.startswith("## "))
    if scen:
        L += _scenario_section(num, scen) + [""]
        num += 1
    L += _gold_section(num, goldset_n, gold, frame_ms)
    L += ["", "## Cost", "",
          "LLM usage of each run that made calls (cached stages are never re-billed, so a re-score "
          "costs nothing but Voyage):", "", "| date | what ran | calls | input tokens | output tokens |",
          "|---|---|---|---|---|"]
    for u in usage_log or [{"date": "this run", "note": "", **cost}]:
        L.append(f"| {u['date']} | {u.get('note', '')} | {u.get('calls', 0):,} | "
                 f"{u.get('input_tokens', 0):,} | {u.get('output_tokens', 0):,} |")
    return "\n".join(L) + "\n"
