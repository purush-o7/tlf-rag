"""Standalone, parameter-driven book-corpus retrievers — the plug-and-play primitives the AI calls
as tools (MCP-style).

They do NOT frame or decide *what* to retrieve; the caller passes a query (plus optional lens / tags
/ k) and gets ranked results back. Two composable tools:

- ``retrieve_tags``     — nearest canonical concepts from ``knowledge.tag_vocab`` (vocabulary
  resolution: "what does the corpus call this?", optionally within one lens).
- ``retrieve_concepts`` — nearest concept-units from ``knowledge.book_chunks``. If ``tags`` are
  supplied, the query vector is enriched with their centroid (the validated enriched-query trick),
  so the AI can first resolve tags, then pass them here for a sharper pull.

Both embed the query with the corpus's own model (voyage-4-large, 1024-dim) so the vectors are
comparable, and read the shared global corpus (no ``tenant_id``); ``tenant_id`` only selects the
embedding key (BYOK).
"""

from __future__ import annotations

import uuid

from sqlalchemy import select

from app.core.db_engine import db_manager
from app.core.settings import settings
from app.models.central.book import BookChunk, BookDocument
from app.models.central.knowledge_vocab import TagVocab
from app.services.embeddings.service import embedding_service


async def _embed(query: str, tenant_id: uuid.UUID | None) -> list[float]:
    return await embedding_service.embed_query(
        query, provider=settings.book_embedding_provider,
        model=settings.book_embedding_model, tenant_id=tenant_id)


async def retrieve_tags(
    query: str, *, lens: str | None = None, k: int = 8, tenant_id: uuid.UUID | None = None,
) -> list[dict]:
    """Resolve the nearest canonical tags for a phrase (optionally restricted to one lens)."""
    q = (query or "").strip()
    if not q:
        return []
    qvec = await _embed(q, tenant_id)
    dist = TagVocab.embedding.cosine_distance(qvec)
    stmt = select(TagVocab.canonical, TagVocab.lens, dist.label("d"))
    if lens:
        stmt = stmt.where(TagVocab.lens == lens)
    stmt = stmt.order_by(dist).limit(k)
    async with db_manager.get_session() as s:
        rows = (await s.execute(stmt)).all()
    return [{"tag": r.canonical, "lens": r.lens, "score": round(1 - float(r.d), 4)} for r in rows]


async def retrieve_concepts(
    query: str, *, lens: str | None = None, tags: list[str] | None = None, k: int = 10,
    enrich: float = 0.5, tenant_id: uuid.UUID | None = None,
) -> list[dict]:
    """Semantic search over the book concept-units. If ``tags`` are given, the query vector is
    enriched with their centroid before searching. Optional ``lens`` filter."""
    q = (query or "").strip()
    if not q:
        return []
    qvec = [float(x) for x in await _embed(q, tenant_id)]

    if tags:
        async with db_manager.get_session() as s:
            tvecs = (await s.execute(
                select(TagVocab.embedding).where(TagVocab.canonical.in_(list(tags))))).scalars().all()
        if tvecs:
            n = len(tvecs)
            centroid = [sum(float(v[i]) for v in tvecs) / n for i in range(len(qvec))]
            qvec = [qvec[i] + enrich * centroid[i] for i in range(len(qvec))]

    norm = sum(x * x for x in qvec) ** 0.5
    qv = [x / norm for x in qvec] if norm else qvec

    dist = BookChunk.embedding.cosine_distance(qv)
    stmt = (
        select(BookChunk.concept, BookChunk.content, BookChunk.tags, BookChunk.lens,
               BookDocument.title.label("book_title"), BookDocument.author,
               BookDocument.published_year, dist.label("d"))
        .join(BookDocument, BookChunk.document_id == BookDocument.id)
        .where(BookDocument.status == "ready", BookDocument.deleted_at.is_(None))
    )
    if lens:
        stmt = stmt.where(BookChunk.lens == lens)
    stmt = stmt.order_by(dist).limit(k)
    async with db_manager.get_session() as s:
        rows = (await s.execute(stmt)).all()
    return [
        {"concept": r.concept, "content": r.content, "tags": r.tags or [], "lens": r.lens,
         "book_title": r.book_title, "author": r.author, "era": r.published_year,
         "score": round(1 - float(r.d), 4)}
        for r in rows
    ]
