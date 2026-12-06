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
With `query_lane` > 0, a plain dense list on the raw query joins the fusion with that share of the
weight (the lenses share the rest), so a framing that drifts from the question cannot lose it entirely.

`question_fusion` is the path for tag-aware framings (`frame.frame_tagged`), where the tags have already
shaped the wording. For each lens:
  1. each search question retrieves its own top `pool` units by cosine over the whole corpus;
  2. a TAG LANE ranks the units that carry the lens's chosen tags (more chosen tags first, ties by
     cosine to the lens's first question);
  3. those lists merge into one lens list by RRF.
The lens lists then fuse exactly as above.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from app.modules.retrieval.fusion import lens_weights, rrf, top
from app.modules.retrieval.index import CorpusIndex


QUERY_LANE = "query"


@dataclass
class LensTrace:
    lens: str
    phrase: str
    weight: int
    share: float
    resolved: list[tuple[str, float]]                                # blind framing: tags resolved by vector
    questions: list[str] = field(default_factory=list)              # tag-aware: the search questions
    tags: list[tuple[str, int]] = field(default_factory=list)       # tag-aware: chosen tags, passage counts


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n or 1.0)


def lens_fusion(index: CorpusIndex, framing: dict[str, dict], phrase_vecs: dict[str, np.ndarray], *,
                pool: int, k_out: int, k_rrf: int, tilt: float, enrich: float, dedup: float,
                k_tags: int, query_vec: np.ndarray | None = None,
                query_lane: float = 0.0) -> tuple[list[tuple[int, float, str]], list[LensTrace]]:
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
    if query_vec is not None and query_lane > 0:
        weights = {l: w * (1.0 - query_lane) for l, w in weights.items()}
        weights[QUERY_LANE] = query_lane
        ranked[QUERY_LANE] = [int(i) for i in np.argsort(-(index.unit_mat @ _unit(query_vec)))[:pool]]
    scores, best = rrf(ranked, weights, k_rrf)
    out = [(d, scores[d], best[d]) for d in top(scores, k_out)]
    return out, trace


def tag_lane(index: CorpusIndex, tags: list[str], qvec: np.ndarray, pool: int) -> list[int]:
    """Units carrying any of `tags`: more of them first, ties broken by cosine to `qvec`."""
    counts = Counter(r for t in tags for r in index.tag_units.get(t, ()))
    if not counts:
        return []
    rows = list(counts)
    sims = index.unit_mat[rows] @ qvec
    order = sorted(range(len(rows)), key=lambda i: (-counts[rows[i]], -float(sims[i]), rows[i]))
    return [rows[i] for i in order[:pool]]


def question_fusion(index: CorpusIndex, framing: dict[str, dict], question_vecs: dict[str, list[np.ndarray]],
                    *, pool: int, k_out: int, k_rrf: int, tilt: float,
                    use_tag_lane: bool = True) -> tuple[list[tuple[int, float, str]], list[LensTrace]]:
    """Fusion for tag-aware framings. Returns ([(unit row, fused score, top lens)], per-lens trace)."""
    ranked: dict[str, list[int]] = {}
    for lens in framing:
        vecs = [_unit(np.asarray(v, dtype=np.float32)) for v in question_vecs[lens]]
        lists = {f"q{j}": [int(i) for i in np.argsort(-(index.unit_mat @ v))[:pool]]
                 for j, v in enumerate(vecs)}
        chosen = framing[lens].get("tags") or []
        if use_tag_lane and chosen:
            lists["tags"] = tag_lane(index, chosen, vecs[0], pool)
        scores, _ = rrf(lists, None, k_rrf)
        ranked[lens] = top(scores, pool)

    weights = lens_weights({l: framing[l]["weight"] for l in ranked}, tilt)
    scores, best = rrf(ranked, weights, k_rrf)
    out = [(d, scores[d], best[d]) for d in top(scores, k_out)]
    trace = [LensTrace(lens=l, phrase=framing[l]["phrase"], weight=framing[l]["weight"], share=weights[l],
                       resolved=[], questions=list(framing[l]["questions"]),
                       tags=[(t, len(index.tag_units.get(t, ()))) for t in framing[l].get("tags") or []])
             for l in sorted(ranked, key=lambda l: -weights[l])]
    return out, trace
