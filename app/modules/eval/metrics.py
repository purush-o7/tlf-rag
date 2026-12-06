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


# --- multi-facet metrics: `grades` maps unit id -> [grade 0-2 per facet]; unjudged units count as 0 ---

def _gain(g: int) -> float:
    return g / 2.0


def alpha_ndcg(ranked: list[str], grades: dict[str, list[int]], n_facets: int, *, k: int = 10,
               alpha: float = 0.5) -> float:
    """nDCG where a facet's gain decays by (1 - alpha) each time an earlier result already covered it.

    Rewards a top-k that covers every facet over one that repeats the strongest facet. The ideal
    ranking is built greedily from all judged units, the usual approximation.
    """
    def dcg(order: list[str]) -> float:
        seen = [0] * n_facets
        total = 0.0
        for i, d in enumerate(order[:k]):
            g = grades.get(d, [0] * n_facets)
            total += sum(_gain(g[f]) * (1 - alpha) ** seen[f] for f in range(n_facets)) / math.log2(i + 2)
            for f in range(n_facets):
                seen[f] += g[f] > 0
        return total

    pool, ideal, seen = dict(grades), [], [0] * n_facets
    for _ in range(min(k, len(pool))):
        best = max(pool, key=lambda d: (sum(_gain(pool[d][f]) * (1 - alpha) ** seen[f]
                                            for f in range(n_facets)), d))
        ideal.append(best)
        for f in range(n_facets):
            seen[f] += pool[best][f] > 0
        del pool[best]
    best_dcg = dcg(ideal)
    return dcg(ranked) / best_dcg if best_dcg else 0.0


def facet_stats(ranked: list[str], grades: dict[str, list[int]], n_facets: int, *,
                k: int = 10) -> dict[str, float]:
    """Coverage of the facets by the top k.

    facet_recall: share of facets with a fully relevant (grade 2) unit in the top k.
    all_facets: 1 if every facet has one, else 0.
    facet_rr: mean over facets of 1 / rank of its first grade-2 unit (0 if none).
    """
    first = [0] * n_facets
    for i, d in enumerate(ranked[:k], 1):
        g = grades.get(d, [0] * n_facets)
        for f in range(n_facets):
            if g[f] == 2 and not first[f]:
                first[f] = i
    found = sum(1 for r in first if r)
    return {"facet_recall": found / n_facets,
            "all_facets": float(found == n_facets),
            "facet_rr": sum(1.0 / r for r in first if r) / n_facets}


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
