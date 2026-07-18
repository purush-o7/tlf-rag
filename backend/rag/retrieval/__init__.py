"""Book retrieval (D3). Dense scoring + small-to-big parent expansion is the locked default;
hybrid + reranker land in Phase 5. ``search_books`` is the single entry point."""

from app.services.rag.retrieval.service import search_books

__all__ = ["search_books"]
