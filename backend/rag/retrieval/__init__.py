"""Book retrieval (D3). Dense scoring + small-to-big parent expansion is the default; hybrid
(dense + BM25 + RRF, Phase 5a) and reranker (Phase 5b) register alongside it and are selected via
``book_retrieval_strategy``. ``search_books`` is the single entry point."""

from app.services.rag.retrieval.service import search_books

__all__ = ["search_books"]
