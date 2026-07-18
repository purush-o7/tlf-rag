"""Resolve a retrieval strategy by config name (docs/rag/03-retrieval.md)."""

from __future__ import annotations

from app.services.rag.retrieval.base import Retriever
from app.services.rag.retrieval.dense import DenseRetriever


def get_retriever(name: str, *, provider: str | None, model: str | None) -> Retriever:
    if name == "dense":
        return DenseRetriever(provider=provider, model=model)
    # hybrid (dense + BM25) and reranked land in Phase 5.
    raise ValueError(f"Unknown or not-yet-implemented retrieval strategy: {name!r}")
