"""Reranker (Phase 5b) — a cross-encoder second stage over retrieved candidates.

Stage 1 (dense/hybrid) is fast but approximate; stage 2 scores each (query, unit) pair jointly for
true relevance and re-sorts. Uses Voyage ``rerank-2.5`` over the **tenant's own Voyage key** (strict
BYOK — same key as embeddings, no new secret). Degrades gracefully: no key or an API error keeps the
stage-1 order rather than failing the query.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import replace

import httpx

from app.services.config_service import config_service
from app.services.rag.retrieval.base import Hit, Retriever

logger = logging.getLogger(__name__)

_VOYAGE_RERANK_URL = "https://api.voyageai.com/v1/rerank"


class VoyageReranker:
    name = "voyage"
    default_model = "rerank-2.5"

    def __init__(self, *, model: str | None = None, tenant_id: uuid.UUID | None = None) -> None:
        self._model = model or self.default_model
        self._tenant_id = tenant_id

    async def rerank(self, query: str, hits: list[Hit], *, top_k: int) -> list[Hit]:
        if not hits:
            return []
        order = await self._score(query, [h.content for h in hits], top_k=top_k)
        if not order:  # no key / API error → keep the stage-1 ordering
            return hits[:top_k]
        out: list[Hit] = []
        for idx, score in order:
            if 0 <= idx < len(hits):
                out.append(replace(hits[idx], score=round(float(score), 4)))
        return out[:top_k]

    async def _score(self, query: str, docs: list[str], *, top_k: int) -> list[tuple[int, float]]:
        """Return [(candidate_index, relevance_score)] best-first, or [] to signal 'keep base order'."""
        key = await config_service.get("voyage_api_key", self._tenant_id)
        if not key:
            return []
        payload = {"query": query, "documents": docs, "model": self._model, "top_k": top_k}
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    _VOYAGE_RERANK_URL, json=payload, headers={"Authorization": f"Bearer {key}"})
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:  # noqa: BLE001 — reranking is best-effort; fall back to base order
            logger.warning("book rerank failed (%s) — keeping base order", exc)
            return []
        return [(int(r["index"]), float(r.get("relevance_score", 0.0)))
                for r in data.get("data", [])]


class RerankedRetriever:
    """Decorator: pull a wider candidate set from a base retriever, then rerank down to k."""

    def __init__(self, *, base: Retriever, reranker: VoyageReranker, candidate_k: int) -> None:
        self._base = base
        self._reranker = reranker
        self._candidate_k = candidate_k

    async def search(self, query: str, *, k: int, min_score: float) -> list[Hit]:
        if not query.strip():
            return []
        candidates = await self._base.search(query, k=self._candidate_k, min_score=min_score)
        if not candidates:
            return []
        return await self._reranker.rerank(query, candidates, top_k=k)
