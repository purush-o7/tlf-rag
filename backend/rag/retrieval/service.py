"""search_books — the single retrieval entry point (config-driven, small-to-big)."""

from __future__ import annotations

import uuid

from app.core.settings import settings
from app.services.config_service import config_service
from app.services.rag.retrieval.base import Hit
from app.services.rag.retrieval.registry import get_retriever


async def _cfg(key: str) -> str:
    val = await config_service.get(key)  # global/platform config (strategy, model names, floor)
    return val if val is not None else str(getattr(settings, key))


async def search_books(
    query: str, *, tenant_id: uuid.UUID | None = None,
    k: int | None = None, min_score: float | None = None,
) -> list[Hit]:
    """Top-k book concept-units for a query (dense cosine + relevance floor), each expanded to its
    parent section. The corpus is central; the *query* is embedded with the tenant's own key
    (strict BYOK) — ``tenant_id=None`` uses the platform key. Strategy/provider are global config."""
    strategy = await _cfg("book_retrieval_strategy")
    provider = await _cfg("book_embedding_provider")
    model = await _cfg("book_embedding_model")
    kk = k if k is not None else int(await _cfg("book_retrieval_k"))
    floor = min_score if min_score is not None else float(await _cfg("book_min_score"))
    candidate_k = int(await _cfg("book_hybrid_candidate_k"))
    rrf_k = int(await _cfg("book_rrf_k"))
    rerank_model = await _cfg("book_rerank_model")
    rerank_candidate_k = int(await _cfg("book_rerank_candidate_k"))
    retriever = get_retriever(
        strategy, provider=provider, model=model, tenant_id=tenant_id,
        candidate_k=candidate_k, rrf_k=rrf_k,
        rerank_model=rerank_model, rerank_candidate_k=rerank_candidate_k)
    return await retriever.search(query, k=kk, min_score=floor)
