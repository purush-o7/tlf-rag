"""Run the evaluation and write docs/EVAL.md.

    python -m scripts.run_eval                    # goldset (generated once) + scenarios
    python -m scripts.run_eval --no-scenarios     # goldset only
    python -m scripts.run_eval --size 200         # goldset size when generating it

Needs VOYAGE_API_KEY and a Claude API credential. Generated data is cached in data/eval/.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from app.core.settings import ROOT, get_settings
from app.integrations.embeddings import Voyage
from app.integrations.llm import USAGE, AsyncLLM
from app.modules.eval import goldset as gs
from app.modules.eval.harness import FramingCache, prepare_framings, report, run_goldset, run_scenarios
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

        (out / "results.json").write_text(json.dumps(
            {"goldset": gold_res, "scenarios": scen_res}, indent=1, default=list, ensure_ascii=False))
        corpus = {"books": len(index.books), "units": len(index.units), "tags": len(index.tags)}
        md = report(s, corpus, len(gold), gold_res, scen_res, cache.frame_ms, vars(USAGE))
        (ROOT / "docs" / "EVAL.md").write_text(md)
        print(f"\nwrote docs/EVAL.md and {out / 'results.json'}")
        print(f"LLM usage: {USAGE.calls} calls, {USAGE.input_tokens:,} in, {USAGE.output_tokens:,} out")
    finally:
        await voyage.aclose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--no-scenarios", action="store_true")
    asyncio.run(main(ap.parse_args()))
