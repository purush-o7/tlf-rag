"""Resolve a retrieval strategy by config name (docs/rag/03-retrieval.md, 09-phase-5-hybrid-rerank.md)."""

from __future__ import annotations

import uuid

from app.services.rag.retrieval.base import Retriever
from app.services.rag.retrieval.dense import DenseRetriever
from app.services.rag.retrieval.hybrid import HybridRetriever
from app.services.rag.retrieval.rerank import RerankedRetriever, VoyageReranker
from app.services.rag.retrieval.sparse import SparseRetriever


def get_retriever(
    name: str, *, provider: str | None, model: str | None, tenant_id: uuid.UUID | None,
    candidate_k: int = 20, rrf_k: int = 60,
    rerank_model: str | None = None, rerank_candidate_k: int = 20,
) -> Retriever:
    if name == "dense":
        return DenseRetriever(provider=provider, model=model, tenant_id=tenant_id)
    if name in ("bm25", "sparse"):
        return SparseRetriever(tenant_id=tenant_id)
    if name == "hybrid":
        return HybridRetriever(
            dense=DenseRetriever(provider=provider, model=model, tenant_id=tenant_id),
            sparse=SparseRetriever(tenant_id=tenant_id),
            candidate_k=candidate_k, rrf_k=rrf_k,
        )
    if name == "reranked":
        # Stage 1 = hybrid, fanning out at least as wide as the rerank pool; stage 2 = Voyage rerank.
        base = HybridRetriever(
            dense=DenseRetriever(provider=provider, model=model, tenant_id=tenant_id),
            sparse=SparseRetriever(tenant_id=tenant_id),
            candidate_k=max(candidate_k, rerank_candidate_k), rrf_k=rrf_k,
        )
        return RerankedRetriever(
            base=base, reranker=VoyageReranker(model=rerank_model, tenant_id=tenant_id),
            candidate_k=rerank_candidate_k,
        )
    raise ValueError(f"Unknown retrieval strategy: {name!r}")
