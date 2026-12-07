"""Ranking metrics: single-answer lookup (recall, MRR, nDCG) and multi-facet coverage (alpha-nDCG)."""

from __future__ import annotations

import math
import random
import statistics


def recall_at(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def summarize(rows: list[dict]) -> dict:
    """rows: [{ranked: [...], relevant: set, ms: float}] -> mean metrics and latency percentiles."""
    if not rows:
        return {}
    out = {
        "n": len(rows),
        "recall@1": statistics.fmean(recall_at(r["ranked"], r["relevant"], 1) for r in rows),
        "recall@5": statistics.fmean(recall_at(r["ranked"], r["relevant"], 5) for r in rows),
        "recall@10": statistics.fmean(recall_at(r["ranked"], r["relevant"], 10) for r in rows),
        "mrr@10": statistics.fmean(reciprocal_rank(r["ranked"], r["relevant"], 10) for r in rows),
        "ndcg@10": statistics.fmean(ndcg_at(r["ranked"], r["relevant"], 10) for r in rows),
    }
    ms = sorted(r["ms"] for r in rows)
    out["p50_ms"] = ms[len(ms) // 2]
    out["p95_ms"] = ms[min(len(ms) - 1, int(len(ms) * 0.95))]
    return out


def bootstrap_ci(values: list[float], *, iters: int = 2000, seed: int = 7) -> tuple[float, float]:
    """95% bootstrap interval of the mean, so small differences are not over-read."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(iters))
    return means[int(iters * 0.025)], means[int(iters * 0.975)]


# --- graded metrics: `rel` maps unit id -> grade 0-2; unjudged units count as 0 ---

def graded_ndcg(ranked: list[str], rel: dict[str, int], *, k: int = 10) -> float:
    """nDCG with graded relevance (gain 2^g - 1, so a 2 is worth three 1s); unjudged units count 0.

    The ideal is the k best grades among all judged units for the query.
    """
    def dcg(gains: list[int]) -> float:
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))

    ideal = dcg(sorted(rel.values(), reverse=True))
    return dcg([rel.get(d, 0) for d in ranked]) / ideal if ideal else 0.0


def precision_at(ranked: list[str], rel: dict[str, int], *, k: int = 10, min_grade: int = 1) -> float:
    """Share of the top k graded at least `min_grade`."""
    top = ranked[:k]
    return sum(rel.get(d, 0) >= min_grade for d in top) / len(top) if top else 0.0


def paired_bootstrap(a: list[float], b: list[float], *, iters: int = 2000,
                     seed: int = 7) -> dict[str, float]:
    """Mean of a - b over paired items, its 95% interval, and the share of resamples where a > b."""
    diffs = [x - y for x, y in zip(a, b)]
    if not diffs:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.0}
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(iters))
    return {"diff": statistics.fmean(diffs), "lo": means[int(iters * 0.025)],
            "hi": means[int(iters * 0.975)], "p_better": sum(m > 0 for m in means) / iters}
