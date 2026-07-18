"""Resolve a retrieval strategy by config name (docs/rag/03-retrieval.md, 09-phase-5-hybrid-rerank.md)."""

from __future__ import annotations

import uuid

from app.services.rag.retrieval.base import Retriever
from app.services.rag.retrieval.dense import DenseRetriever
from app.services.rag.retrieval.hybrid import HybridRetriever
from app.services.rag.retrieval.sparse import SparseRetriever


def get_retriever(
    name: str, *, provider: str | None, model: str | None, tenant_id: uuid.UUID | None,
    candidate_k: int = 20, rrf_k: int = 60,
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
    # reranked lands in Phase 5b.
    raise ValueError(f"Unknown or not-yet-implemented retrieval strategy: {name!r}")
