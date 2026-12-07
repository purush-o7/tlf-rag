"""Tag-guided Lens Fusion: per-lens retrieval steered by the tag vocabulary, fused by weighted RRF.

For each lens the FRAME step chose:
  1. take the lens phrase's vector pv;
  2. RESOLVE the nearest canonical tags inside that lens, dropping near-synonym resolutions
     (cosine > dedup) so the tag signal spans distinct concepts;
  3. ENRICH the query: normalize(pv + enrich * centroid(resolved tag vectors)), pulling it toward
     the corpus's own vocabulary (a unit tagged `breakout` still meets a resolved `break-out`);
  4. take the top `pool` units by cosine over the whole corpus (semantic, so the pool stays focused
     however big the vocabulary grows).
Then fuse the per-lens lists with weighted RRF, the weights blending the LLM's importance with uniform.
This is the `tlf` mode, kept for comparison; `map` mode (see `service.py`) replaced it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.modules.retrieval.fusion import lens_weights, rrf, top
from app.modules.retrieval.index import CorpusIndex



@dataclass
class LensTrace:
    lens: str
    phrase: str
    weight: int
    share: float
    resolved: list[tuple[str, float]]                                # tags resolved by vector


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n or 1.0)


def lens_fusion(index: CorpusIndex, framing: dict[str, dict], phrase_vecs: dict[str, np.ndarray], *,
                pool: int, k_out: int, k_rrf: int, tilt: float, enrich: float, dedup: float,
                k_tags: int) -> tuple[list[tuple[int, float, str]], list[LensTrace]]:
    """Returns ([(unit row, fused score, top lens)], per-lens trace)."""
    ranked: dict[str, list[int]] = {}
    resolved: dict[str, list[tuple[str, float]]] = {}
    for lens in framing:
        pv = _unit(np.asarray(phrase_vecs[lens], dtype=np.float32))
        kept, kept_vecs = [], []
        for tag, sim in index.resolve_tags(pv, lens, k_tags):
            tv = index.tag_mat[index.tag_pos[tag]]
            if kept_vecs and max(float(kv @ tv) for kv in kept_vecs) > dedup:
                continue
            kept.append((tag, sim))
            kept_vecs.append(tv)
        resolved[lens] = kept
        q = _unit(pv + enrich * np.mean(np.array(kept_vecs), axis=0)) if kept_vecs else pv
        sims = index.unit_mat @ q
        ranked[lens] = [int(i) for i in np.argsort(-sims)[:pool]]

    weights = lens_weights({l: framing[l]["weight"] for l in ranked}, tilt)
    trace = [LensTrace(lens=l, phrase=framing[l]["phrase"], weight=framing[l]["weight"],
                       share=weights[l], resolved=resolved[l])
             for l in sorted(ranked, key=lambda l: -weights[l])]
    scores, best = rrf(ranked, weights, k_rrf)
    out = [(d, scores[d], best[d]) for d in top(scores, k_out)]
    return out, trace
