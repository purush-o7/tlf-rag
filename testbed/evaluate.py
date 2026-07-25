"""End-to-end evaluation: run every scenario through the v2 retrieval pipeline, LLM-judge the result,
and classify each 'missing' concept as CORPUS-GAP (absent from the corpus) vs RETRIEVAL-GAP (present
but not surfaced). Aggregate into a weak-spot report by axis.

  python evaluate.py            # all scenarios
  python evaluate.py options    # only scenarios whose id/axis contains 'options'

Outputs: eval_results.json (full), EVAL_REPORT.md (human-readable weak-spot report).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from embedder import embed
from frame import frame
from judge import judge
from run import path_lens_tag
from scenarios import SCENARIOS
from store import build

HERE = Path(__file__).resolve().parent


def _corpus_index(store):
    """Searchable text per unit, for gap classification."""
    blobs = []
    for u in store.units:
        t = " ".join([u.get("concept") or "", u.get("synopsis") or "",
                      (u.get("content") or "")[:600], " ".join(u.get("tags_raw") or u.get("tags") or [])])
        blobs.append(t.lower())
    return blobs


def _corpus_hits(blobs, concept: str) -> int:
    c = re.sub(r"\(.*?\)", "", concept.strip().lower())      # drop parenthetical qualifiers
    c = re.sub(r"\s+", " ", c).strip(" .,-")
    if len(c) < 3:
        return 0
    variants = {c, c.replace(" ", "-"), c.replace("-", " ")}
    pats = [re.compile(r"\b" + re.escape(v) + r"\b") for v in variants]
    return sum(1 for b in blobs if any(p.search(b) for p in pats))


def main():
    args = [a.lower() for a in sys.argv[1:] if not a.startswith("--")]
    scen = [s for s in SCENARIOS if not args or any(a in s["id"] or a in s["axis"] for a in args)]
    log = lambda *a: print(*a, flush=True)

    store = build(log=log, max_per_category=None, min_tag_freq=2)
    blobs = _corpus_index(store)

    log(f"\nframing {len(scen)} scenarios via claude -p …")
    framings = {}
    for s in scen:
        framings[s["id"]] = frame(s["situation"])
        log(f"  {s['id']:26} {[(l, d['weight']) for l, d in framings[s['id']].items()]}")
    warm = [s["situation"] for s in scen] + [d["phrase"] for s in scen for d in framings[s["id"]].values()]
    log(f"pre-warming {len(warm)} query embeds …")
    embed(warm, input_type="query", log=log)

    results = []
    for s in scen:
        framing = framings[s["id"]]
        sit_vec = embed([s["situation"]], input_type="query")[0]
        _, out, wmap = path_lens_tag(store, framing, sit_vec)
        units_for_judge = [(lens, (u.get("concept") or u.get("title") or ""), (u.get("synopsis") or ""))
                           for u, lens, _ in out]
        jr = judge(s["situation"], s["expect"], units_for_judge)
        # classify each missing concept
        missing = []
        for m in jr.get("missing", []):
            hits = _corpus_hits(blobs, m)
            missing.append({"concept": m, "corpus_hits": hits,
                            "gap": "retrieval-gap" if hits >= 2 else "corpus-gap"})
        rec = {"id": s["id"], "axis": s["axis"], "relevance": jr.get("relevance"),
               "covered": jr.get("covered", []), "missing": missing, "note": jr.get("note", ""),
               "top_units": [f"[{lens}] {u.get('concept') or u.get('title')}" for u, lens, _ in out[:6]],
               "weights": {k: round(v, 2) for k, v in sorted(wmap.items(), key=lambda kv: -kv[1])}}
        results.append(rec)
        r = rec["relevance"]
        log(f"  judged {s['id']:26} rel={r}  missing={[m['concept']+':'+m['gap'][0] for m in missing]}")

    (HERE / "eval_results.json").write_text(json.dumps(results, indent=2))
    _report(results)


def _report(results):
    rels = [r["relevance"] for r in results if isinstance(r["relevance"], int)]
    by_axis = defaultdict(list)
    for r in results:
        by_axis[r["axis"]].append(r)
    corpus_gaps = defaultdict(list)   # concept -> [scenario ids]
    for r in results:
        for m in r["missing"]:
            if m["gap"] == "corpus-gap":
                corpus_gaps[m["concept"]].append(r["id"])

    lines = ["# Evaluation report — v2 pipeline over the scenario suite\n"]
    lines.append(f"Scenarios: {len(results)}  |  mean relevance: "
                 f"{sum(rels)/len(rels):.2f}/5  |  scored: {len(rels)}\n")

    lines.append("## Mean relevance by axis")
    lines.append("| axis | scenarios | mean rel |")
    lines.append("|---|---|---|")
    for axis, rs in sorted(by_axis.items(), key=lambda kv: np.mean([x['relevance'] for x in kv[1] if isinstance(x['relevance'],int)] or [0])):
        rr = [x["relevance"] for x in rs if isinstance(x["relevance"], int)]
        lines.append(f"| {axis} | {len(rs)} | {(sum(rr)/len(rr) if rr else 0):.2f} |")

    lines.append("\n## Weakest scenarios (relevance ≤ 3)")
    lines.append("| id | axis | rel | missing (gap) | note |")
    lines.append("|---|---|---|---|---|")
    for r in sorted(results, key=lambda x: (x["relevance"] if isinstance(x["relevance"], int) else 0)):
        if isinstance(r["relevance"], int) and r["relevance"] <= 3:
            miss = ", ".join(f"{m['concept']}({m['gap'][0]})" for m in r["missing"])
            lines.append(f"| {r['id']} | {r['axis']} | {r['relevance']} | {miss} | {r['note'][:80]} |")

    lines.append("\n## CORPUS GAPS — concepts the judge wanted that are ABSENT from the corpus")
    lines.append("(these drive resource recommendations)\n")
    lines.append("| concept | scenarios needing it |")
    lines.append("|---|---|")
    for concept, ids in sorted(corpus_gaps.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {concept} | {', '.join(ids)} |")

    lines.append("\n## RETRIEVAL GAPS — concepts present in corpus but not surfaced")
    lines.append("(these are tunable in the pipeline, not corpus problems)\n")
    seen = set()
    for r in results:
        for m in r["missing"]:
            if m["gap"] == "retrieval-gap" and m["concept"] not in seen:
                seen.add(m["concept"])
                lines.append(f"- {m['concept']}  (corpus hits: {m['corpus_hits']}; e.g. {r['id']})")

    (HERE / "EVAL_REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines[:14]))
    print(f"\nwrote eval_results.json + EVAL_REPORT.md")


if __name__ == "__main__":
    main()
