"""Run the multi-facet evaluation: questions, framings, pooled grading, retrieval metrics, answers, judges.

Every stage is cached under `data/eval/multifacet/` and saved as it goes, so a stopped run resumes where
it left off and a re-run with the caches in place costs only Voyage calls. A stage with any failed item
stops the run (re-run to fill the gaps) rather than reporting numbers over a partial set.

Framing is run `runs` times per question (separate caches), because TLF's retrieval depends on one LLM
call whose output varies; baselines are deterministic and run once. Answers use framing run 0.
Blind and tag-aware framings (`tag_framing`) have separate caches, so adding one style never re-runs
the other.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from app.modules.answer.service import AnswerService
from app.modules.eval import multifacet as mf
from app.modules.eval.answer_judge import judge_answer, pairwise
from app.modules.eval.harness import FramingCache, Variant, prepare_framings, service_for
from app.modules.eval.metrics import (alpha_ndcg, bootstrap_ci, facet_stats, graded_ndcg,
                                      paired_bootstrap, precision_at)
from app.modules.retrieval.service import RetrievalService

MF_VARIANTS = [
    Variant("bm25", "bm25"),
    Variant("dense", "dense"),
    Variant("hybrid", "hybrid"),
    Variant("dense + rerank", "dense", rerank=True),
    Variant("hybrid + rerank", "hybrid", rerank=True),
    Variant("tlf", "tlf"),
    Variant("tlf (no tag enrichment)", "tlf", overrides={"enrich": 0.0}),
    Variant("tlf + rerank", "tlf", rerank=True),
    Variant("tlf, top 3 lenses", "tlf", overrides={"max_lenses": 3}),
    Variant("tlf, top 4 lenses", "tlf", overrides={"max_lenses": 4}),
    Variant("tlf, lenses weighted 2+", "tlf", overrides={"min_lens_weight": 2}),
    Variant("tlf + query lane", "tlf", overrides={"query_lane": 0.25}),
    Variant("tlf-tags", "tlf", overrides={"tag_framing": True}),
    Variant("tlf-tags, no tag lane", "tlf", overrides={"tag_framing": True, "tag_lane": False}),
    Variant("tlf-tags + rerank", "tlf", rerank=True, overrides={"tag_framing": True}),
]
ANSWER_VARIANTS = ["dense", "hybrid + rerank", "tlf", "tlf + rerank", "tlf-tags + rerank"]
PAIRS = [("tlf", "hybrid + rerank"), ("tlf + rerank", "hybrid + rerank"), ("tlf", "dense"),
         ("tlf-tags + rerank", "hybrid + rerank"), ("tlf-tags + rerank", "tlf + rerank")]
COMPARE = [("tlf", "dense"), ("tlf", "hybrid + rerank"), ("tlf + rerank", "hybrid + rerank"),
           ("tlf-tags + rerank", "hybrid + rerank"), ("tlf-tags + rerank", "tlf + rerank")]
RETRIEVAL_COMPARE = COMPARE + [("tlf + rerank", "dense + rerank"),
                               ("tlf-tags + rerank", "dense + rerank"),
                               ("tlf-tags", "tlf"), ("tlf-tags", "tlf-tags, no tag lane"),
                               ("tlf (no tag enrichment)", "tlf")]
RETRIEVAL_METRICS = ["ndcg", "alpha_ndcg", "facet_recall", "all_facets", "facet_rr", "precision",
                     "precision_2"]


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


def question_metrics(ranked: list[str], grades: dict[str, dict], n_facets: int, k: int) -> dict:
    """Every retrieval metric for one question's ranking, from its graded pool."""
    overall = {u: g["overall"] for u, g in grades.items()}
    facets = {u: g["f"] for u, g in grades.items()}
    row = facet_stats(ranked, facets, n_facets, k=k)
    row["ndcg"] = graded_ndcg(ranked, overall, k=k)
    row["alpha_ndcg"] = alpha_ndcg(ranked, facets, n_facets, k=k)
    row["precision"] = precision_at(ranked, overall, k=k, min_grade=1)
    row["precision_2"] = precision_at(ranked, overall, k=k, min_grade=2)
    return row


def _mean(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else 0.0


async def run_multifacet(base: RetrievalService, out_dir: Path, *, n: int = 60, runs: int = 3,
                         k: int = 10, answer_k: int = 8, check_n: int = 200, concurrency: int = 6,
                         log=print) -> dict:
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

    # 2. framings, `runs` independent passes per style (blind / tag-aware), each cached on its own
    blind = [FramingCache(out_dir / f"framings_r{r}.json") for r in range(runs)]
    tagged = [FramingCache(out_dir / f"framings_tags_r{r}.json", tagged=True) for r in range(runs)]
    styles = {service_for(base, v).s.tag_framing for v in MF_VARIANTS if v.mode == "tlf"}
    for cache in (blind if False in styles else []) + (tagged if True in styles else []):
        await prepare_framings(base, situations, cache, concurrency=concurrency, log=log)

    def caches_for(v: Variant) -> list[FramingCache]:
        return tagged if service_for(base, v).s.tag_framing else blind

    # 3. retrieval: variant -> run -> question id -> ranked unit ids
    rankings: dict[str, list[dict[str, list[str]]]] = {}
    for v in MF_VARIANTS:
        svc = service_for(base, v)
        rankings[v.name] = []
        for r in range(runs if v.mode == "tlf" else 1):
            ranked: dict[str, list[str]] = {}

            async def search(q, svc=svc, v=v, r=r, ranked=ranked):
                fr = caches_for(v)[r].data.get(q["situation"]) if v.mode == "tlf" else None
                res = await svc.search(q["situation"], mode=v.mode, k=k, rerank=v.rerank, framing=fr)
                ranked[q["id"]] = [ids[h.row] for h in res.hits]

            await _each(questions, search, 8, f"retrieval {v.name}", log)
            rankings[v.name].append(ranked)

    JsonStore(out_dir / "rankings.json", data=rankings).save()      # for the viewer and audits

    # 4. pooled graded relevance: overall + per facet, each unit read in full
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

    # 4b. grader check: re-grade a seeded sample of non-seed units in fresh batches
    check = JsonStore(out_dir / "qrels_v2_check.json")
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
    first = [qrels.data[qid][u] for qid, u in sample]
    second = [check.data[f"{qid}|{u}"] for qid, u in sample]
    grader = {"overall": mf.agreement([g["overall"] for g in first], [g["overall"] for g in second]),
              "facets": mf.agreement([x for g in first for x in g["f"]],
                                     [x for g in second for x in g["f"]])}
    log(f"  grader agreement: overall kappa {grader['overall']['kappa']:.2f}, "
        f"facets kappa {grader['facets']['kappa']:.2f}")

    # 5. retrieval metrics: mean per run, then over runs; per-question values for paired tests
    retrieval: dict[str, dict] = {}
    per_q: dict[str, dict[str, list[float]]] = {}
    for name, per_run in rankings.items():
        run_means: dict[str, list[float]] = {m: [] for m in RETRIEVAL_METRICS}
        q_vals: dict[str, list[list[float]]] = {m: [[] for _ in questions] for m in RETRIEVAL_METRICS}
        for ranked in per_run:
            rows = []
            for qi, q in enumerate(questions):
                row = question_metrics(ranked[q["id"]], qrels.data[q["id"]], len(q["facets"]), k)
                rows.append(row)
                for m in RETRIEVAL_METRICS:
                    q_vals[m][qi].append(row[m])
            for m in RETRIEVAL_METRICS:
                run_means[m].append(_mean(r[m] for r in rows))
        per_q[name] = {m: [_mean(v) for v in q_vals[m]] for m in RETRIEVAL_METRICS}
        retrieval[name] = {m: _mean(run_means[m]) for m in RETRIEVAL_METRICS}
        retrieval[name]["runs"] = len(per_run)
        for m in ("ndcg", "alpha_ndcg"):
            retrieval[name][f"{m}_ci"] = bootstrap_ci(per_q[name][m])
            if len(per_run) > 1:
                retrieval[name][f"{m}_runs"] = run_means[m]
        log(f"  {name:26} nDCG {retrieval[name]['ndcg']:.3f}  alpha-nDCG {retrieval[name]['alpha_ndcg']:.3f}  "
            f"facets {retrieval[name]['facet_recall']:.3f}  all {retrieval[name]['all_facets']:.3f}")
    compare = {f"{a} vs {b}": {m: paired_bootstrap(per_q[a][m], per_q[b][m])
                                for m in ("ndcg", "alpha_ndcg", "facet_recall")}
               for a, b in RETRIEVAL_COMPARE}

    # 6. answers, from framing run 0
    answers = JsonStore(out_dir / "answers.json")
    variants = {v.name: v for v in MF_VARIANTS}
    jobs = [(q, name) for name in ANSWER_VARIANTS for q in questions
            if f"{q['id']}|{name}" not in answers.data]
    log(f"answers: {len(jobs)} to write")

    async def write(job):
        q, name = job
        v = variants[name]
        svc = service_for(base, v)
        fr = caches_for(v)[0].data.get(q["situation"]) if v.mode == "tlf" else None
        res = await svc.search(q["situation"], mode=v.mode, k=answer_k, rerank=v.rerank, framing=fr)
        a = await AnswerService(svc, llm, base.s).compose(q["situation"], res)
        answers.data[f"{q['id']}|{name}"] = {"text": a.text, "sources": [ids[h.row] for h in res.hits],
                                            "cited": a.cited}
        answers.save()

    await _each(jobs, write, concurrency, "answers", log)
    answers.save()

    # 7. answer judge
    judged = JsonStore(out_dir / "answer_judgments.json")
    jobs = [(q, name) for name in ANSWER_VARIANTS for q in questions
            if f"{q['id']}|{name}" not in judged.data]
    log(f"answer judgments: {len(jobs)} to make")

    async def judge(job):
        q, name = job
        a = answers.data[f"{q['id']}|{name}"]
        judged.data[f"{q['id']}|{name}"] = await judge_answer(
            q, a["text"], [units_by_id[u] for u in a["sources"]], llm, base.s.judge_effort)
        judged.save()

    await _each(jobs, judge, concurrency, "answer judge", log)
    judged.save()

    # 8. blind pairwise preference, both orders
    pairs = JsonStore(out_dir / "pairwise.json")
    jobs = [(q, a, b, order) for a, b in PAIRS for q in questions for order in ("ab", "ba")
            if f"{q['id']}|{a}|{b}|{order}" not in pairs.data]
    log(f"pairwise: {len(jobs)} to make")

    async def prefer(job):
        q, a, b, order = job
        ta, tb = answers.data[f"{q['id']}|{a}"]["text"], answers.data[f"{q['id']}|{b}"]["text"]
        first, second = (ta, tb) if order == "ab" else (tb, ta)
        pairs.data[f"{q['id']}|{a}|{b}|{order}"] = await pairwise(q["situation"], first, second, llm,
                                                                  base.s.judge_effort)
        pairs.save()

    await _each(jobs, prefer, concurrency, "pairwise", log)
    pairs.save()

    return {"n": len(questions), "runs": runs, "k": k, "answer_k": answer_k,
            "framing": framing_stats(blind, situations),
            "framing_tags": framing_stats(tagged, situations) if True in styles else None,
            "retrieval": retrieval, "compare": compare, "grader": grader,
            "pool": {"units": sum(len(g) for g in qrels.data.values()),
                     "overall": dict(sorted(Counter(str(g["overall"]) for gs in qrels.data.values()
                                                    for g in gs.values()).items()))},
            "answers": answer_summary(questions, judged.data),
            "pairwise": pair_summary(questions, pairs.data),
            "lens_mix": dict(sorted(_lens_mix(questions).items()))}


def _lens_mix(questions: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for q in questions:
        for f in q["facets"]:
            out[f["lens"]] = out.get(f["lens"], 0) + 1
    return out


def framing_stats(caches: list[FramingCache], situations: list[str]) -> dict:
    """Lenses per framing, and how much the lens set agrees between runs (mean pairwise Jaccard)."""
    sets = [[set(c.data.get(s, {})) for c in caches] for s in situations]
    sizes = [len(x) for runs in sets for x in runs]
    jac = []
    for runs in sets:
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                u = runs[i] | runs[j]
                jac.append(len(runs[i] & runs[j]) / len(u) if u else 1.0)
    out = {"lenses_mean": _mean(sizes), "lenses_max": max(sizes, default=0),
           "run_agreement": _mean(jac) if jac else None}
    entries = [d for c in caches for s in situations for d in c.data.get(s, {}).values()]
    if entries and all("questions" in d for d in entries):
        kept = sum(len(d["tags"]) for d in entries)
        dropped = sum(d.get("dropped_tags", 0) for d in entries)
        gaps = [g for c in caches for s in situations for g in c.not_covered.get(s, [])]
        out.update({"questions_per_lens": _mean(len(d["questions"]) for d in entries),
                    "tags_per_lens": _mean(len(d["tags"]) for d in entries),
                    "invalid_tag_share": dropped / (kept + dropped) if kept + dropped else 0.0,
                    "not_covered_per_question": len(gaps) / (len(situations) * len(caches)),
                    "not_covered_examples": [g for g, _ in Counter(g.lower() for g in gaps).most_common(20)]})
    return out


def answer_summary(questions: list[dict], judged: dict) -> dict:
    out = {}
    for name in ANSWER_VARIANTS:
        rows = [judged[f"{q['id']}|{name}"] for q in questions]
        cov = [sum(r["facets"]) / (2 * len(r["facets"])) for r in rows]
        out[name] = {"coverage": _mean(cov), "coverage_ci": bootstrap_ci(cov),
                     "all_facets": _mean(float(all(x == 2 for x in r["facets"])) for r in rows),
                     "grounded": _mean(r["grounded"] for r in rows),
                     "depth": _mean(r["depth"] for r in rows), "per_q": cov}
    for a, b in COMPARE:
        if a in out and b in out:
            out[f"{a} vs {b}"] = paired_bootstrap(out[a]["per_q"], out[b]["per_q"])
    return out


def pair_summary(questions: list[dict], pairs: dict) -> dict:
    """Score per question: mean over both orders of 1 (a wins), 0.5 (tie), 0 (b wins)."""
    out = {}
    for a, b in PAIRS:
        scores, wins, losses = [], 0, 0
        for q in questions:
            ab = pairs[f"{q['id']}|{a}|{b}|ab"]["winner"]
            ba = pairs[f"{q['id']}|{a}|{b}|ba"]["winner"]
            s = ({"A": 1.0, "tie": 0.5, "B": 0.0}[ab] + {"B": 1.0, "tie": 0.5, "A": 0.0}[ba]) / 2
            scores.append(s)
            wins += s == 1.0
            losses += s == 0.0
        out[f"{a} vs {b}"] = {"score": _mean(scores), "ci": bootstrap_ci(scores), "wins": wins,
                              "losses": losses, "split": len(scores) - wins - losses}
    return out


def _f(x: float) -> str:
    return f"{x:.3f}"


def _ci(pair) -> str:
    return f"{pair[0]:.3f}–{pair[1]:.3f}"


def _spread(s: dict, m: str) -> str:
    return f"{min(s[m + '_runs']):.3f}–{max(s[m + '_runs']):.3f}" if f"{m}_runs" in s else "–"


def report_sections(mfr: dict, first: int = 1) -> list[str]:
    """Markdown for the multi-facet results: retrieval first, then the earlier answer-level results."""
    n, runs, fs = mfr["n"], mfr["runs"], mfr["framing"]
    mix = ", ".join(f"{l} {c}" for l, c in sorted(mfr["lens_mix"].items(), key=lambda kv: -kv[1]))
    agree = f"{fs['run_agreement']:.2f}" if fs["run_agreement"] is not None else "n/a"
    pool, gr = mfr["pool"], mfr["grader"]
    L = [f"## {first}. Multi-facet questions: retrieval", "",
         f"{n} questions, each one plain message a trader might send (\"…how should I think about this?\"), "
         "built from three passages in different lenses so that a full analysis needs all three angles "
         "(`app/modules/eval/multifacet.py`). Every method gets the same single question; TLF frames it "
         "into lenses itself, the baselines retrieve on it once. Browse every question, ranking and "
         "grade in [eval_viewer.html](eval_viewer.html).", "",
         f"Angles by lens: {mix}.", "",
         "### How it is scored", "",
         f"**The answer key.** The top {mfr['k']} of every variant and every framing run are pooled per "
         f"question ({pool['units']:,} passages in all, about {pool['units'] / n:.0f} per question). "
         "Claude reads each pooled passage in full (the same text an answer would see) and grades it "
         "0/1/2 twice over:", "",
         "- **overall**: how useful it is for analysing the situation as a whole, including aspects "
         "outside the three angles (2 = an analyst would cite it, 1 = partly useful);",
         "- **per angle**: whether it teaches the idea that angle needs, through any example or wording.", "",
         "Passages outside the pool count as 0. Overall grades in the pool: "
         + ", ".join(f"{c:,} graded {g}" for g, c in pool["overall"].items()) + ".", "",
         f"**Can the grades be trusted?** {gr['overall']['n']} pooled passages (seeds excluded) were "
         "graded a second time in fresh batches. Overall grade: "
         f"{gr['overall']['exact']:.0%} identical, {gr['overall']['within_1']:.0%} within one, weighted "
         f"kappa {gr['overall']['kappa']:.2f}. Angle grades: {gr['facets']['exact']:.0%} identical, "
         f"kappa {gr['facets']['kappa']:.2f} (above 0.6 is usually read as substantial agreement, above "
         "0.8 as near-perfect).", "",
         "**The metrics** (all over the top 10):", "",
         "- **nDCG@10**: are these the most relevant passages, best first? Overall grades, gain 2^g − 1 "
         "(a 2 is worth three 1s), each rank discounted by log2(rank + 1), divided by the best possible "
         "top 10 from the pool.",
         "- **α-nDCG@10** (α = 0.5): relevance plus spread across the three angles. Angle grades; an "
         "angle's gain halves each time a higher passage already touched it, so ten passages on one "
         "angle score below passages that span all three.",
         "- **angles covered**: share of the three angles with a passage graded 2 for it; **all 3**: "
         "share of questions with all three; **first-hit RR**: mean over the angles of 1 / rank of the "
         "angle's first grade-2 passage.",
         "- **P@10 ≥ 1** and **P@10 = 2**: share of the top 10 graded at least 1, and exactly 2, overall.", "",
         f"TLF variants are the mean over {runs} framing runs (framing is an LLM call and varies); the "
         "spread columns give the lowest and highest run. 95% intervals bootstrap the questions.", "",
         "### Results", "",
         "| variant | nDCG@10 | 95% CI | spread | α-nDCG@10 | 95% CI | spread | angles covered | all 3 | "
         "first-hit RR | P@10 ≥ 1 | P@10 = 2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in mfr["retrieval"].items():
        L.append(f"| {name} | {_f(s['ndcg'])} | {_ci(s['ndcg_ci'])} | {_spread(s, 'ndcg')} | "
                 f"{_f(s['alpha_ndcg'])} | {_ci(s['alpha_ndcg_ci'])} | {_spread(s, 'alpha_ndcg')} | "
                 f"{_f(s['facet_recall'])} | {_f(s['all_facets'])} | {_f(s['facet_rr'])} | "
                 f"{_f(s['precision'])} | {_f(s['precision_2'])} |")
    L += ["", "Paired differences (same questions; bootstrap of the per-question differences, so an "
          "interval that excludes 0 is a real difference at this sample size):", "",
          "| comparison | nDCG diff [95% CI] | α-nDCG diff [95% CI] | angles covered diff [95% CI] |",
          "|---|---|---|---|"]
    for key, c in mfr["compare"].items():
        cells = [f"{c[m]['diff']:+.3f} [{c[m]['lo']:+.3f}, {c[m]['hi']:+.3f}]"
                 for m in ("ndcg", "alpha_ndcg", "facet_recall")]
        L.append(f"| {key} | " + " | ".join(cells) + " |")
    L += ["", f"Blind framings averaged {fs['lenses_mean']:.1f} lenses (max {fs['lenses_max']}); the lens "
          f"sets of two runs of the same question overlap {agree} (Jaccard)."]
    ft = mfr.get("framing_tags")
    if ft:
        tagree = f"{ft['run_agreement']:.2f}" if ft["run_agreement"] is not None else "n/a"
        L += ["", "`tlf-tags` variants use the tag-aware framing: Claude reads the knowledge map (every tag "
              "in each lens with its passage count) and writes search questions per lens in the corpus's "
              f"vocabulary. It chose {ft['lenses_mean']:.1f} lenses on average (lens-set overlap across "
              f"runs {tagree}), {ft['questions_per_lens']:.1f} questions and {ft['tags_per_lens']:.1f} "
              f"tags per lens; {ft['invalid_tag_share']:.1%} of the tags it named were not in the map. It "
              f"flagged {ft['not_covered_per_question']:.1f} angles per question as not in the books, most "
              "often: " + ", ".join(ft["not_covered_examples"][:8]) + "."]

    if mfr.get("answers"):
        ans = mfr["answers"]
        L += ["", f"## {first + 1}. Multi-facet questions: answers (earlier run)", "",
              f"Each method's top {mfr['answer_k']} fed the `/ask` prompt; a judge scored each answer's "
              "coverage of the three angles (0/1/2 each), groundedness and depth (0-5), and a blind judge "
              "picked the better of two answers in both orders. Not re-run with the new grading.", "",
              "| variant | coverage | 95% CI | grounded | depth |", "|---|---|---|---|---|"]
        for name in (x for x in ANSWER_VARIANTS if x in ans):
            a = ans[name]
            L.append(f"| {name} | {_f(a['coverage'])} | {_ci(a['coverage_ci'])} | {a['grounded']:.2f} | "
                     f"{a['depth']:.2f} |")
        L += ["", "| blind preference | score | 95% CI | won both | lost both | split or tie |",
              "|---|---|---|---|---|---|"]
        for key, pr in mfr["pairwise"].items():
            L.append(f"| {key} | {_f(pr['score'])} | {_ci(pr['ci'])} | {pr['wins']} | {pr['losses']} | "
                     f"{pr['split']} |")
    return L
