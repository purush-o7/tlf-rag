"""Run the context-retrieval evaluation on the multi-facet questions: search questions, pooled grading,
two metrics, paired comparisons.

The claim under test: for a situation-style question that needs several pieces of context, topic-map
search (Claude reads a coarse topic map and writes search questions, each runs through dense search, the
merged list is reranked) puts more useful passages in its top 10 than the same question-writing without
a map, and than plain search with rerank.

Five variants, each there for a reason:
- dense + rerank, hybrid + rerank: the baselines, one search on the user's own wording;
- no-map questions + dense + rerank: questions written without any map (the baseline for the method);
- tag map + dense + rerank: questions written from the fine tag map;
- topic map + dense + rerank: the method, questions written from the coarse topic map.

Every stage is cached under `data/eval/multifacet/` and saved as it goes, so a stopped run resumes where
it left off and a re-run with the caches in place costs only Voyage calls. A stage with any failed item
stops the run (re-run to fill the gaps) rather than reporting numbers over a partial set. Question
writing is an LLM call whose output varies, so map variants run `runs` times (separate caches) and
report the mean; the baselines are deterministic and run once.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from app.modules.eval import multifacet as mf
from app.modules.eval.harness import PlanCache, Variant, prepare_framings, service_for
from app.modules.eval.metrics import bootstrap_ci, graded_ndcg, paired_bootstrap, precision_at
from app.modules.retrieval.service import RetrievalService

METHOD = "topic map + dense + rerank"
BASELINE = "no-map questions + dense + rerank"
TAG_MAP = "tag map + dense + rerank"
MF_VARIANTS = [
    Variant("dense + rerank", "dense", rerank=True),
    Variant("hybrid + rerank", "hybrid", rerank=True),
    Variant(BASELINE, "map", rerank=True, overrides={"map_guided": False, "map_search": "dense"}),
    Variant(TAG_MAP, "map", rerank=True, overrides={"map_terms": "tags", "map_search": "dense"}),
    Variant(METHOD, "map", rerank=True, overrides={"map_terms": "topics", "map_search": "dense"}),
]
COMPARE = [(METHOD, BASELINE), (METHOD, TAG_MAP), (METHOD, "dense + rerank"),
           (BASELINE, "dense + rerank"), (TAG_MAP, BASELINE)]
RETRIEVAL_METRICS = ["ndcg", "precision"]
METRIC_LABELS = {"ndcg": "nDCG@10", "precision": "useful in top 10"}


class JsonStore:
    def __init__(self, path: Path, data: dict | None = None):
        self.path = path
        self.data: dict = data if data is not None else (
            json.loads(path.read_text()) if path.exists() else {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True, ensure_ascii=False))


async def _each(items, fn, concurrency: int, stage: str, log) -> None:
    """Run fn over items concurrently; log failures and stop after the stage if any failed."""
    sem = asyncio.Semaphore(concurrency)
    failed = []

    async def one(x):
        async with sem:
            try:
                await fn(x)
            except Exception as exc:          # noqa: BLE001 - reported and re-raised below
                failed.append(x)
                log(f"  {stage} failed: {str(exc)[:160]}")

    await asyncio.gather(*(one(x) for x in items))
    if failed:
        raise RuntimeError(f"{stage}: {len(failed)} items failed; re-run to resume from the cache")


def question_metrics(ranked: list[str], grades: dict[str, dict], k: int) -> dict:
    """Both metrics for one question's ranking, from the overall grades of its pool."""
    overall = {u: g["overall"] for u, g in grades.items()}
    return {"ndcg": graded_ndcg(ranked, overall, k=k),
            "precision": precision_at(ranked, overall, k=k, min_grade=1)}


def _mean(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else 0.0


PLAN_LABELS = {(False, "tags"): "nomap", (False, "topics"): "nomap", (True, "tags"): "tags",
               (True, "topics"): "topics"}
# named for the generic base prompt; plans_nomap / plans_map / plans_topics hold the older prompt's questions
PLAN_FILES = {"nomap": "plans_generic", "tags": "plans_generic_tags", "topics": "plans_generic_topics"}


def plan_key(base: RetrievalService, v: Variant) -> tuple[bool, str]:
    """(guided, effective map kind) of a map variant; unguided questions do not depend on the kind."""
    s = service_for(base, v).s
    kind = base.index.effective_map(s.map_terms)
    return (s.map_guided, kind if s.map_guided else "tags")


def plan_cache(out_dir: Path, run: int, guided: bool, kind: str = "tags") -> PlanCache:
    label = PLAN_LABELS[(guided, kind)]
    return PlanCache(out_dir / f"{PLAN_FILES[label]}_r{run}.json", guided=guided, terms=kind)


async def run_multifacet(base: RetrievalService, out_dir: Path, *, n: int = 60, runs: int = 3,
                         k: int = 10, check_n: int = 200, concurrency: int = 6, log=print) -> dict:
    index, llm = base.index, base.llm
    ids = [u.id for u in index.units]
    units_by_id = {u.id: u for u in index.units}

    # 1. questions
    qs = JsonStore(out_dir / "questions.json")
    anchors = mf.plan_anchors(index, n)
    missing = [i for i in range(1, len(anchors) + 1) if f"mf-{i:03d}" not in qs.data]
    log(f"questions: {len(qs.data)} cached, generating {len(missing)}")
    await mf.generate(index, llm, anchors, qs.data, concurrency=concurrency, on_item=qs.save, log=log)
    qs.save()
    questions = [qs.data[q] for q in sorted(qs.data)]
    log(f"questions: {len(questions)} usable")
    situations = [q["situation"] for q in questions]

    # 2. search questions, `runs` independent passes per style (with / without the map)
    keys = {v.name: plan_key(base, v) for v in MF_VARIANTS if v.mode == "map"}
    plans = {key: [plan_cache(out_dir, r, *key) for r in range(runs)] for key in dict.fromkeys(keys.values())}
    for caches in plans.values():
        for cache in caches:
            await prepare_framings(base, situations, cache, concurrency=concurrency, log=log)

    # 3. retrieval: variant -> run -> question id -> ranked unit ids
    rankings: dict[str, list[dict[str, list[str]]]] = {}
    for v in MF_VARIANTS:
        svc = service_for(base, v)
        caches = plans[keys[v.name]] if v.mode == "map" else [None]
        rankings[v.name] = []
        for cache in caches:
            ranked: dict[str, list[str]] = {}

            async def search(q, svc=svc, v=v, cache=cache, ranked=ranked):
                plan = cache.data.get(q["situation"]) if cache else None
                res = await svc.search(q["situation"], mode=v.mode, k=k, rerank=v.rerank, plan=plan)
                ranked[q["id"]] = [ids[h.row] for h in res.hits]

            await _each(questions, search, 8, f"retrieval {v.name}", log)
            rankings[v.name].append(ranked)

    JsonStore(out_dir / "rankings.json", data=rankings).save()      # for the viewer and audits

    # 4. pooled graded relevance, each unit read in full; grades already made are reused
    qrels = JsonStore(out_dir / "qrels_v2.json")

    async def grade(q):
        pool = [f["seed"] for f in q["facets"]]
        for per_run in rankings.values():
            for ranked in per_run:
                pool += ranked[q["id"]]
        have = qrels.data.setdefault(q["id"], {})
        todo = [units_by_id[u] for u in dict.fromkeys(pool) if u not in have]
        if todo:
            have.update(await mf.grade(q, todo, llm, effort=base.s.judge_effort))
            qrels.save()

    log("grading the pooled results")
    await _each(questions, grade, concurrency, "grading", log)
    qrels.save()

    # 4b. grader check: re-grade a sample of non-seed units in fresh batches. Once a sample exists it is
    # kept, so growing the pool does not re-draw it.
    check = JsonStore(out_dir / "qrels_v2_check.json")
    if len(check.data) >= check_n:
        sample = [tuple(key.split("|", 1)) for key in sorted(check.data)[:check_n]]
    else:
        seeds = {(q["id"], f["seed"]) for q in questions for f in q["facets"]}
        pairs = sorted((qid, u) for qid, g in qrels.data.items() for u in g if (qid, u) not in seeds)
        sample = random.Random(11).sample(pairs, min(check_n, len(pairs)))
    by_q: dict[str, list[str]] = {}
    for qid, u in sample:
        if f"{qid}|{u}" not in check.data:
            by_q.setdefault(qid, []).append(u)
    log(f"grader check: {sum(len(v) for v in by_q.values())} to re-grade")
    qmap = {q["id"]: q for q in questions}

    async def regrade(qid):
        got = await mf.grade(qmap[qid], [units_by_id[u] for u in by_q[qid]], llm,
                             effort=base.s.judge_effort)
        for u, g in got.items():
            check.data[f"{qid}|{u}"] = g
        check.save()

    await _each(list(by_q), regrade, concurrency, "grader check", log)
    check.save()
    grader = mf.agreement([qrels.data[qid][u]["overall"] for qid, u in sample],
                          [check.data[f"{qid}|{u}"]["overall"] for qid, u in sample])
    log(f"  grader agreement: kappa {grader['kappa']:.2f}")

    # 5. metrics: mean per run, then over runs; per-question values for the paired tests
    retrieval: dict[str, dict] = {}
    per_q: dict[str, dict[str, list[float]]] = {}
    for name, per_run in rankings.items():
        run_means: dict[str, list[float]] = {m: [] for m in RETRIEVAL_METRICS}
        q_vals: dict[str, list[list[float]]] = {m: [[] for _ in questions] for m in RETRIEVAL_METRICS}
        for ranked in per_run:
            rows = [question_metrics(ranked[q["id"]], qrels.data[q["id"]], k) for q in questions]
            for m in RETRIEVAL_METRICS:
                run_means[m].append(_mean(r[m] for r in rows))
                for qi, r in enumerate(rows):
                    q_vals[m][qi].append(r[m])
        per_q[name] = {m: [_mean(v) for v in q_vals[m]] for m in RETRIEVAL_METRICS}
        retrieval[name] = {"runs": len(per_run)}
        for m in RETRIEVAL_METRICS:
            retrieval[name][m] = _mean(run_means[m])
            retrieval[name][f"{m}_ci"] = bootstrap_ci(per_q[name][m])
            if len(per_run) > 1:
                retrieval[name][f"{m}_runs"] = run_means[m]
        log(f"  {name:36} nDCG@10 {retrieval[name]['ndcg']:.3f}  useful {retrieval[name]['precision']:.3f}")
    compare = {f"{a} vs {b}": {m: paired_bootstrap(per_q[a][m], per_q[b][m]) for m in RETRIEVAL_METRICS}
               for a, b in COMPARE}

    return {"kind": "context", "n": len(questions), "runs": runs, "k": k,
            "retrieval": retrieval, "compare": compare, "grader": grader,
            "plans": {PLAN_LABELS[key]: plan_stats(caches, situations) for key, caches in plans.items()},
            "pool": {"units": sum(len(g) for g in qrels.data.values()),
                     "overall": dict(sorted(Counter(str(g["overall"]) for gs in qrels.data.values()
                                                    for g in gs.values()).items()))}}


def plan_stats(caches: list[PlanCache], situations: list[str]) -> dict:
    """How many questions and tags Claude wrote, how many tags were invalid, and what it flagged."""
    plans = [c.data[s] for c in caches for s in situations if s in c.data]
    qs = [q for p in plans for q in p["questions"]]
    kept = sum(len(q["tags"]) for q in qs)
    dropped = sum(p.get("dropped_tags", 0) for p in plans)
    gaps = [g for p in plans for g in p.get("not_covered", [])]
    return {"questions_per_plan": _mean(len(p["questions"]) for p in plans),
            "tags_per_question": _mean(len(q["tags"]) for q in qs),
            "invalid_tag_share": dropped / (kept + dropped) if kept + dropped else 0.0,
            "not_covered_per_plan": len(gaps) / len(plans) if plans else 0.0,
            "not_covered_examples": [g for g, _ in Counter(g.lower() for g in gaps).most_common(12)]}


def _f(x: float) -> str:
    return f"{x:.3f}"


def _ci(pair) -> str:
    return f"{pair[0]:.3f}–{pair[1]:.3f}"


def _spread(s: dict, m: str) -> str:
    return f"{min(s[m + '_runs']):.3f}–{max(s[m + '_runs']):.3f}" if f"{m}_runs" in s else "–"


def _diff(c: dict) -> str:
    return f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"


def verdict(mfr: dict) -> str:
    """The decision rule fixed before the run: the method must beat no-map questions + dense + rerank on
    nDCG@10 with a paired 95% interval that excludes 0."""
    c = mfr["compare"][f"{METHOD} vs {BASELINE}"]["ndcg"]
    if c["lo"] > 0:
        return f"**Passes.** {METHOD} beats {BASELINE} on nDCG@10 by {_diff(c)}; the interval excludes 0."
    return f"**Does not pass.** {METHOD} vs {BASELINE} on nDCG@10: {_diff(c)}; the interval includes 0."


def report_sections(mfr: dict, first: int = 1) -> list[str]:
    """Markdown for the context-retrieval results."""
    if mfr.get("kind") != "context":
        return []
    n, runs, pool, gr = mfr["n"], mfr["runs"], mfr["pool"], mfr["grader"]
    L = [f"## {first}. Context retrieval (multi-facet questions)", "",
         f"{n} questions, each one plain message a trader might send (\"…how should I think about this?\"), "
         "built so that thinking it through needs several pieces of context from different parts of the "
         "books (`app/modules/eval/multifacet.py`). Every method gets the same single question. Browse "
         "every question, ranking and grade in [eval_viewer.html](eval_viewer.html).", "",
         "**The method** (`map` mode): Claude reads a topic map (subjects per lens with passage counts, a "
         "coarse layer over the fine tags) and writes 3-5 search questions; each runs through dense search; "
         "lists merge by rank fusion; reranked against the original question.", "",
         "### How it is scored", "",
         f"**The answer key.** The top {mfr['k']} of every variant and every run are pooled per question, "
         "together with passages graded in earlier runs "
         f"({pool['units']:,} passages in all, about {pool['units'] / n:.0f} per question). Claude reads "
         "each passage in full and grades how useful it is for thinking the situation through: 2 = an "
         "analyst would cite it, 1 = partly useful, 0 = not useful. Passages outside the pool count as 0. "
         "Grades in the pool: " + ", ".join(f"{c:,} graded {g}" for g, c in pool["overall"].items()) + ".",
         "",
         f"**Can the grades be trusted?** {gr['n']} pooled passages were graded a second time in fresh "
         f"batches: {gr['exact']:.0%} identical, {gr['within_1']:.0%} within one, weighted kappa "
         f"{gr['kappa']:.2f} (above 0.6 is usually read as substantial agreement).", "",
         "**The two metrics** (over the top 10):", "",
         "- **nDCG@10**: are the most useful passages at the top? Gain 2^g − 1 (a 2 is worth three 1s), "
         "each rank discounted by log2(rank + 1), divided by the best possible top 10 from the pool.",
         "- **useful in top 10**: the share of the top 10 graded at least 1.", "",
         f"Map variants are the mean over {runs} runs of question writing (an LLM call that varies); the "
         "spread column gives the lowest and highest run. 95% intervals bootstrap the questions.", "",
         "### Results", "",
         "| variant | nDCG@10 | 95% CI | spread | useful in top 10 | 95% CI |", "|---|---|---|---|---|---|"]
    for name, s in mfr["retrieval"].items():
        L.append(f"| {name} | {_f(s['ndcg'])} | {_ci(s['ndcg_ci'])} | {_spread(s, 'ndcg')} | "
                 f"{_f(s['precision'])} | {_ci(s['precision_ci'])} |")
    L += ["", "Paired differences (same questions; bootstrap of the per-question differences, so an "
          "interval that excludes 0 is a real difference at this sample size):", "",
          "| comparison | nDCG@10 diff [95% CI] | useful in top 10 diff [95% CI] |", "|---|---|---|"]
    for key, c in mfr["compare"].items():
        L.append(f"| {key} | {_diff(c['ndcg'])} | {_diff(c['precision'])} |")
    L += ["", "**Decision rule, fixed before the run:** the method must beat no-map questions + dense "
          "+ rerank on nDCG@10 with a paired interval that excludes 0. " + verdict(mfr)]
    plans = mfr["plans"]
    label = "topics" if plans.get("topics") else "tags"
    pm = plans.get(label) or {"questions_per_plan": 0}
    if pm["questions_per_plan"]:
        L += ["", f"With the {'topic' if label == 'topics' else 'tag'} map, Claude wrote {pm['questions_per_plan']:.1f} questions per situation, "
              f"{pm['tags_per_question']:.1f} terms per question; {pm['invalid_tag_share']:.1%} of the terms "
              f"it named were not in the map. It flagged {pm['not_covered_per_plan']:.1f} things per "
              "situation as not in the books, most often: " + ", ".join(pm["not_covered_examples"][:8]) + "."]
    return L
