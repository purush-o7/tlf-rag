"""Rank fusion: weighted reciprocal-rank fusion (RRF) and the lens weights it uses."""

from __future__ import annotations

import numpy as np


def rrf(rankings: dict[str, list[int]], weights: dict[str, float] | None = None,
        k: int = 60) -> tuple[dict[int, float], dict[int, str]]:
    """score(d) = sum over lists L of w_L / (k + rank_L(d)), rank from 0.

    Rank-based, so lists whose raw scores live on different scales (cosine vs BM25, or different
    lenses) combine fairly. Also returns, per document, the list that contributed most.
    """
    scores: dict[int, float] = {}
    best: dict[int, tuple[str, float]] = {}
    for name, ranked in rankings.items():
        w = 1.0 if weights is None else weights.get(name, 0.0)
        for rank, d in enumerate(ranked):
            c = w / (k + rank)
            scores[d] = scores.get(d, 0.0) + c
            if d not in best or c > best[d][1]:
                best[d] = (name, c)
    return scores, {d: b[0] for d, b in best.items()}


def lens_weights(importance: dict[str, float], tilt: float) -> dict[str, float]:
    """Blend the LLM's importance scores (normalised) with uniform weights.

    `tilt` is the share taken from the LLM; the uniform share guarantees no framed lens drops to zero.
    """
    names = list(importance)
    if not names:
        return {}
    aw = np.array([float(importance[n]) for n in names])
    aw = aw / (aw.sum() or 1.0)
    uni = np.ones(len(names)) / len(names)
    w = (1.0 - tilt) * uni + tilt * aw
    return {n: float(w[i]) for i, n in enumerate(names)}


def top(scores: dict[int, float], k: int) -> list[int]:
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
