"""Dense retriever — pgvector cosine over book concept-units, with small-to-big parent expansion.

Matches on the small unit (precise), joins its section for the parent context, and the document for
the citation. Applies the relevance floor so an off-topic query returns nothing rather than noise.
The query is embedded with the same provider the corpus was embedded with (config-driven).
"""

from __future__ import annotations

import uuid

from sqlalchemy import select

from app.core.db_engine import db_manager
from app.models.central.book import BookChunk, BookDocument, BookSection
from app.services.embeddings.service import embedding_service
from app.services.rag.retrieval.base import Hit


class DenseRetriever:
    def __init__(self, *, provider: str | None, model: str | None, tenant_id: uuid.UUID | None) -> None:
        self._provider = provider
        self._model = model
        self._tenant_id = tenant_id

    async def search(self, query: str, *, k: int, min_score: float) -> list[Hit]:
        if not query.strip():
            return []
        qvec = await embedding_service.embed_query(
            query, provider=self._provider, model=self._model, tenant_id=self._tenant_id)
        distance = BookChunk.embedding.cosine_distance(qvec)
        stmt = (
            select(
                BookChunk.id, BookChunk.document_id, BookChunk.title, BookChunk.synopsis,
                BookChunk.concept, BookChunk.tags, BookChunk.content, BookSection.text.label("parent_text"),
                BookSection.chapter, BookDocument.title.label("book_title"),
                BookDocument.author, BookDocument.published_year, distance.label("distance"),
            )
            .join(BookSection, BookChunk.section_id == BookSection.id, isouter=True)
            .join(BookDocument, BookChunk.document_id == BookDocument.id)
            .where(BookDocument.status == "ready", BookDocument.deleted_at.is_(None))
            .order_by(distance)
            .limit(k)
        )
        if min_score > 0:  # similarity ≥ floor ⟺ cosine_distance ≤ 1 - floor
            stmt = stmt.where(distance <= 1 - min_score)
        async with db_manager.get_session() as s:
            rows = (await s.execute(stmt)).all()
        return [
            Hit(
                unit_id=str(r.id), document_id=str(r.document_id),
                score=round(1 - float(r.distance), 4), title=r.title, synopsis=r.synopsis,
                concepts=(r.tags or ([r.concept] if r.concept else [])), content=r.content,
                parent_text=r.parent_text or r.content,
                book_title=r.book_title, author=r.author, era=r.published_year, chapter=r.chapter,
            )
            for r in rows
        ]
