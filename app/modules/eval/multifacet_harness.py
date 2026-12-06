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
import statistics
from collections import Counter
from pathlib import Path

from app.modules.answer.service import AnswerService
from app.modules.eval import multifacet as mf
from app.modules.eval.answer_judge import judge_answer, pairwise
from app.modules.eval.harness import FramingCache, Variant, prepare_framings, service_for
from app.modules.eval.metrics import alpha_ndcg, bootstrap_ci, facet_stats, paired_bootstrap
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
RETRIEVAL_METRICS = ["alpha_ndcg", "facet_recall", "all_facets", "facet_rr", "precision", "redundancy"]


class JsonStore:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict = json.loads(path.read_text()) if path.exists() else {}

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


def _mean(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else 0.0


async def run_multifacet(base: RetrievalService, out_dir: Path, *, n: int = 60, runs: int = 3,
                         k: int = 10, answer_k: int = 8, concurrency: int = 6, log=print) -> dict:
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

    # 4. pooled graded relevance
    qrels = JsonStore(out_dir / "qrels.json")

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

    # 5. retrieval metrics: mean per run, then over runs; per-question values for paired tests
    retrieval: dict[str, dict] = {}
    per_q: dict[str, dict[str, list[float]]] = {}
    for name, per_run in rankings.items():
        run_means: dict[str, list[float]] = {m: [] for m in RETRIEVAL_METRICS}
        q_vals: dict[str, list[list[float]]] = {m: [[] for _ in questions] for m in RETRIEVAL_METRICS}
        for ranked in per_run:
            rows = []
            for qi, q in enumerate(questions):
                g, nf = qrels.data[q["id"]], len(q["facets"])
                row = facet_stats(ranked[q["id"]], g, nf, k=k)
                row["alpha_ndcg"] = alpha_ndcg(ranked[q["id"]], g, nf, k=k)
                rows.append(row)
                for m in RETRIEVAL_METRICS:
                    q_vals[m][qi].append(row[m])
            for m in RETRIEVAL_METRICS:
                run_means[m].append(_mean(r[m] for r in rows))
        per_q[name] = {m: [_mean(v) for v in q_vals[m]] for m in RETRIEVAL_METRICS}
        retrieval[name] = {m: _mean(run_means[m]) for m in RETRIEVAL_METRICS}
        retrieval[name]["runs"] = len(per_run)
        retrieval[name]["alpha_ndcg_ci"] = bootstrap_ci(per_q[name]["alpha_ndcg"])
        if len(per_run) > 1:
            retrieval[name]["alpha_ndcg_runs"] = run_means["alpha_ndcg"]
        log(f"  {name:26} alpha-nDCG {retrieval[name]['alpha_ndcg']:.3f}  "
            f"facets {retrieval[name]['facet_recall']:.3f}  all {retrieval[name]['all_facets']:.3f}")
    compare = {f"{a} vs {b}": {m: paired_bootstrap(per_q[a][m], per_q[b][m])
                                for m in ("alpha_ndcg", "facet_recall")} for a, b in RETRIEVAL_COMPARE}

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
            "retrieval": retrieval, "compare": compare,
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


def report_sections(mfr: dict, first: int = 1) -> list[str]:
    """Markdown for the multi-facet results: answers first, then retrieval coverage."""
    n, runs, fs = mfr["n"], mfr["runs"], mfr["framing"]
    mix = ", ".join(f"{l} {c}" for l, c in sorted(mfr["lens_mix"].items(), key=lambda kv: -kv[1]))
    agree = f"{fs['run_agreement']:.2f}" if fs["run_agreement"] is not None else "n/a"
    L = [f"## {first}. Multi-facet questions: answers", "",
         f"{n} questions, each one plain message a trader might send (\"…what does this mean?\"), built "
         "from three passages in different lenses so that a full answer needs all three angles "
         "(`app/modules/eval/multifacet.py`). Every method gets the same single question; TLF frames it "
         "into lenses itself, the baselines retrieve on it once. Each method's top "
         f"{mfr['answer_k']} feed the same answer prompt as `/ask`.", "",
         f"Facets by lens: {mix}.", "",
         "**Judged answers.** Coverage is the share of the question's facets the answer covers (judge "
         "gives 0/1/2 per facet); all facets is the share of answers covering every facet fully; "
         "grounded and depth are 0-5.", "",
         "| variant | coverage | 95% CI | all facets | grounded | depth |", "|---|---|---|---|---|---|"]
    ans = mfr["answers"]
    for name in (n for n in ANSWER_VARIANTS if n in ans):
        a = ans[name]
        lo, hi = a["coverage_ci"]
        L.append(f"| {name} | {_f(a['coverage'])} | {lo:.3f}–{hi:.3f} | {_f(a['all_facets'])} | "
                 f"{a['grounded']:.2f} | {a['depth']:.2f} |")
    L += ["", "Paired difference in coverage (same questions, bootstrap):", "",
          "| comparison | mean diff | 95% CI | P(first better) |", "|---|---|---|---|"]
    for a, b in COMPARE:
        if f"{a} vs {b}" not in ans:
            continue
        c = ans[f"{a} vs {b}"]
        L.append(f"| {a} vs {b} | {c['diff']:+.3f} | {c['lo']:+.3f} to {c['hi']:+.3f} | "
                 f"{c['p_better']:.2f} |")
    L += ["", "**Blind preference.** The judge sees the question and two answers labelled A and B, "
          "with no method names, and picks the better analysis. Each pair is judged in both orders; a "
          "question scores 1 if the first method wins both, 0 if it loses both, else in between.", "",
          "| pair | score | 95% CI | won both | lost both | split or tie |", "|---|---|---|---|---|---|"]
    for key, p in mfr["pairwise"].items():
        lo, hi = p["ci"]
        L.append(f"| {key} | {_f(p['score'])} | {lo:.3f}–{hi:.3f} | {p['wins']} | {p['losses']} | "
                 f"{p['split']} |")

    L += ["", f"## {first + 1}. Multi-facet questions: retrieval coverage", "",
          f"The top {mfr['k']} of every variant (and every framing run) were pooled per question and the "
          "judge graded each pooled unit 0/1/2 against each facet, so the answer key is not any one "
          "method's idea of similarity.", "",
          "- **α-nDCG@10** (α = 0.5): graded gain, discounted by rank, where a facet's gain halves each "
          "time a higher result already covered it, so ten results on one angle score below results "
          "that span all three.",
          "- **facet recall**: share of facets with a fully relevant unit in the top 10; **all facets**: "
          "share of questions with all three; **facet RR**: mean 1/rank of each facet's first fully "
          "relevant unit.",
          "- **precision**: share of the top 10 relevant to some facet; **redundancy**: share of the "
          "relevant ones that add no facet not already covered above them.", "",
          f"TLF variants are the mean over {runs} framing runs (framing is an LLM call and varies); the "
          f"spread column gives the lowest and highest run. Framings averaged {fs['lenses_mean']:.1f} "
          f"lenses (max {fs['lenses_max']}); the lens sets of two runs of the same question overlap "
          f"{agree} (Jaccard).", ""]
    ft = mfr.get("framing_tags")
    if ft:
        tagree = f"{ft['run_agreement']:.2f}" if ft["run_agreement"] is not None else "n/a"
        L += ["`tlf-tags` variants use the tag-aware framing: Claude reads the knowledge map (every tag "
              "in each lens with its passage count) and writes search questions per lens in the corpus's "
              f"vocabulary. It chose {ft['lenses_mean']:.1f} lenses on average (lens-set overlap across "
              f"runs {tagree}), {ft['questions_per_lens']:.1f} questions and {ft['tags_per_lens']:.1f} "
              f"tags per lens; {ft['invalid_tag_share']:.1%} of the tags it named were not in the map and "
              f"were dropped. It flagged {ft['not_covered_per_question']:.1f} angles per question as not "
              "covered, e.g. " + ", ".join(ft["not_covered_examples"][:8]) + ".", ""]
    L += [
          "| variant | α-nDCG@10 | 95% CI | run spread | facet recall | all facets | facet RR | "
          "precision | redundancy |", "|---|---|---|---|---|---|---|---|---|"]
    for name, s in mfr["retrieval"].items():
        lo, hi = s["alpha_ndcg_ci"]
        spread = (f"{min(s['alpha_ndcg_runs']):.3f}–{max(s['alpha_ndcg_runs']):.3f}"
                  if "alpha_ndcg_runs" in s else "–")
        L.append(f"| {name} | {_f(s['alpha_ndcg'])} | {lo:.3f}–{hi:.3f} | {spread} | "
                 f"{_f(s['facet_recall'])} | {_f(s['all_facets'])} | {_f(s['facet_rr'])} | "
                 f"{_f(s['precision'])} | {_f(s['redundancy'])} |")
    L += ["", "Paired differences (same questions, bootstrap):", "",
          "| comparison | α-nDCG diff | 95% CI | P(first better) | facet recall diff | 95% CI |",
          "|---|---|---|---|---|---|"]
    for key, c in mfr["compare"].items():
        a, f = c["alpha_ndcg"], c["facet_recall"]
        L.append(f"| {key} | {a['diff']:+.3f} | {a['lo']:+.3f} to {a['hi']:+.3f} | {a['p_better']:.2f} | "
                 f"{f['diff']:+.3f} | {f['lo']:+.3f} to {f['hi']:+.3f} |")
    return L
