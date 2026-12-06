"""Ranking metrics for queries with a set of relevant ids."""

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
