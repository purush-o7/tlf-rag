"""Hybrid retriever — dense cosine + sparse BM25 merged by Reciprocal Rank Fusion (RRF).

The production-standard retriever: run both legs to a wider candidate fan-out, then fuse by rank
(not score, so the incompatible cosine/ts_rank scales never need normalising):

    rrf(unit) = Σ_leg 1 / (rrf_k + rank_leg(unit))

A unit ranked high by *either* leg — or modestly by both — rises to the top. Units returned by only
one leg still surface. The fused ``Hit`` keeps the dense cosine as its ``score`` when available (it's
the interpretable one), else the sparse rank score.
"""

from __future__ import annotations

import uuid

from app.services.rag.retrieval.base import Hit, Retriever


class HybridRetriever:
    def __init__(
        self, *, dense: Retriever, sparse: Retriever, candidate_k: int, rrf_k: int,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k

    async def search(self, query: str, *, k: int, min_score: float) -> list[Hit]:
        if not query.strip():
            return []
        # Dense keeps its relevance floor (drops off-topic); sparse self-floors via empty tsquery.
        dense_hits = await self._dense.search(query, k=self._candidate_k, min_score=min_score)
        sparse_hits = await self._sparse.search(query, k=self._candidate_k, min_score=0.0)

        scores: dict[str, float] = {}
        best: dict[str, Hit] = {}
        for leg in (dense_hits, sparse_hits):
            for rank, hit in enumerate(leg):
                scores[hit.unit_id] = scores.get(hit.unit_id, 0.0) + 1.0 / (self._rrf_k + rank + 1)
                # Prefer the dense copy of a unit (its .score is a cosine similarity) when we have it.
                if hit.unit_id not in best or leg is dense_hits:
                    best[hit.unit_id] = hit

        ranked = sorted(best.values(), key=lambda h: scores[h.unit_id], reverse=True)
        return ranked[:k]
