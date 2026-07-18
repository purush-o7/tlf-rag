"""search_books — the single retrieval entry point (config-driven, small-to-big)."""

from __future__ import annotations

from app.core.settings import settings
from app.services.config_service import config_service
from app.services.rag.retrieval.base import Hit
from app.services.rag.retrieval.registry import get_retriever


async def _cfg(key: str) -> str:
    val = await config_service.get(key)
    return val if val is not None else str(getattr(settings, key))


async def search_books(query: str, *, k: int | None = None, min_score: float | None = None) -> list[Hit]:
    """Top-k book concept-units for a query (dense cosine + relevance floor), each expanded to its
    parent section for full context. Provider/strategy come from the DB config store."""
    strategy = await _cfg("book_retrieval_strategy")
    provider = await _cfg("book_embedding_provider")
    model = await _cfg("book_embedding_model")
    kk = k if k is not None else int(await _cfg("book_retrieval_k"))
    floor = min_score if min_score is not None else float(await _cfg("book_min_score"))
    retriever = get_retriever(strategy, provider=provider, model=model)
    return await retriever.search(query, k=kk, min_score=floor)
