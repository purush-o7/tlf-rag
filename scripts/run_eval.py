"""Run the evaluation and write docs/EVAL.md.

    python -m scripts.run_eval                    # goldset (generated once) + scenarios
    python -m scripts.run_eval --multifacet       # + context retrieval on the multi-facet questions
    python -m scripts.run_eval --multifacet --reuse   # keep goldset/scenario results from results.json
    python -m scripts.run_eval --no-scenarios     # goldset only
    python -m scripts.run_eval --size 200         # goldset size when generating it

Needs VOYAGE_API_KEY and a Claude API credential. Generated data is cached in data/eval/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import date

from app.core.settings import ROOT, get_settings
from app.integrations.embeddings import Voyage
from app.integrations.llm import USAGE, AsyncLLM
from app.modules.eval import goldset as gs
from app.modules.eval import multifacet_harness as mfh
from app.modules.eval.harness import FramingCache, prepare_framings, report, run_goldset, run_scenarios
from app.modules.eval.viewer import write_viewer
from app.modules.eval.scenarios import SCENARIOS
from app.modules.retrieval.index import build_index
from app.modules.retrieval.service import RetrievalService


async def main(args) -> None:
    s = get_settings()
    out = s.data_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    voyage, llm = Voyage(s), AsyncLLM(s)
    try:
        index = await build_index(s, voyage, log=print)
        svc = RetrievalService(index, voyage, llm, s)

        gold_f = out / "goldset.json"
        if gold_f.exists():
            gold = json.loads(gold_f.read_text())
        else:
            units = gs.sample_units(index.units, args.size)
            print(f"generating goldset from {len(units)} units")
            gold = await gs.generate(units, llm)
            gold_f.write_text(json.dumps(gold, indent=1, ensure_ascii=False))
        print(f"goldset: {len(gold)} questions")

        cache = FramingCache(out / "framings.json")
        prev = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
        if args.reuse and prev.get("goldset"):
            print("goldset and scenarios: reusing data/eval/results.json")
            gold_res, scen_res = prev["goldset"], prev.get("scenarios")
            cache.frame_ms = prev.get("frame_ms", [])
        else:
            queries = [g["question"] for g in gold]
            if not args.no_scenarios:
                queries += [sc["situation"] for sc in SCENARIOS]
            await prepare_framings(svc, queries, cache)
            print("\ngoldset retrieval")
            gold_res = await run_goldset(svc, gold, cache)
            scen_res = None
            if not args.no_scenarios:
                print("\nscenarios")
                scen_res = await run_scenarios(svc, cache)
            cache.save()

        mf_res = prev.get("multifacet")
        if args.multifacet:
            print("\nmulti-facet questions")
            mf_res = await mfh.run_multifacet(svc, out / "multifacet", n=args.mf_size, runs=args.mf_runs)

        usage_log = prev.get("usage_log", [])
        if USAGE.calls:
            usage_log.append({"date": date.today().isoformat(), "note": args.note,
                              "calls": USAGE.calls, "input_tokens": USAGE.input_tokens,
                              "output_tokens": USAGE.output_tokens})
        (out / "results.json").write_text(json.dumps(
            {"goldset": gold_res, "scenarios": scen_res, "multifacet": mf_res, "frame_ms": cache.frame_ms,
             "usage_log": usage_log}, indent=1, default=list,
            ensure_ascii=False))
        corpus = {"books": len(index.books), "units": len(index.units), "tags": len(index.tags)}
        md = report(s, corpus, len(gold), gold_res, scen_res, cache.frame_ms, vars(USAGE),
                    mfh.report_sections(mf_res) if mf_res else None, usage_log)
        (ROOT / "docs" / "EVAL.md").write_text(md)
        if mf_res and (out / "multifacet" / "rankings.json").exists():
            print(f"wrote {write_viewer(index, out / 'multifacet', ROOT / 'docs' / 'eval_viewer.html', mf_res)}")
        print(f"\nwrote docs/EVAL.md and {out / 'results.json'}")
        print(f"LLM usage: {USAGE.calls} calls, {USAGE.input_tokens:,} in, {USAGE.output_tokens:,} out")
    finally:
        await voyage.aclose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--no-scenarios", action="store_true")
    ap.add_argument("--multifacet", action="store_true", help="run the multi-facet evaluation")
    ap.add_argument("--mf-size", type=int, default=60, help="multi-facet questions to build")
    ap.add_argument("--mf-runs", type=int, default=3, help="question-writing runs per multi-facet question")
    ap.add_argument("--reuse", action="store_true", help="reuse goldset/scenario results.json")
    ap.add_argument("--note", default="", help="what this run adds, for the cost log in EVAL.md")
    asyncio.run(main(ap.parse_args()))
