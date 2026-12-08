"""Score the confirmation run from its committed rankings and grades. No API keys, no network.

    python -m scripts.score_confirm

Does a tag map help a model that is told nothing about the corpus? The rule, fixed before the run, is in
`data/eval/confirm/RULE.md`; the README reports the result.
"""

from __future__ import annotations

import json
from statistics import fmean

from app.core.settings import get_settings
from app.modules.eval.metrics import graded_ndcg, paired_bootstrap, precision_at

PLAIN, GENERIC, MAP = "plain search", "generic", "generic + tag map"


def main() -> None:
    d = get_settings().data_dir / "eval" / "confirm"
    rankings, qrels = (json.loads((d / f).read_text()) for f in ("rankings.json", "qrels.json"))

    def scores(qid: str, ranked: list[str]) -> dict[str, float]:
        grades = qrels[qid]
        overall = {u: g["overall"] for u, g in grades.items()}
        return {"nDCG@10": graded_ndcg(ranked, overall),
                "angles": fmean(any(grades[u]["f"][j] == 2 for u in ranked) for j in range(3)),
                "useful": precision_at(ranked, overall)}

    per = {}                                              # version -> metric -> one value per situation
    for name in (PLAIN, GENERIC, MAP):
        rows = [[scores(q, run["final"]) for run in rankings[q][name]] for q in sorted(rankings)]
        per[name] = {m: [fmean(r[m] for r in runs) for runs in rows] for m in ("nDCG@10", "angles", "useful")}

    print(f"{len(rankings)} situations")
    for name, metrics in per.items():
        print(f"  {name:18}" + "  ".join(f"{m} {fmean(v):.3f}" for m, v in metrics.items()))
    for a, b in ((MAP, GENERIC), (GENERIC, PLAIN), (MAP, PLAIN)):
        print(f"{a} vs {b}")
        for m in per[a]:
            c = paired_bootstrap(per[a][m], per[b][m])
            print(f"  {m:8} {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]")


if __name__ == "__main__":
    main()
