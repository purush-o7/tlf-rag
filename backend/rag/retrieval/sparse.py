"""Sparse retriever — Postgres full-text (BM25-style) over book concept-units.

The keyword half of Anthropic's Contextual Retrieval: it searches the generated ``tsv`` column, which
indexes ``context_prefix + content`` (the same enriched text the dense side embeds). Catches exact
terminology dense vectors miss — indicator names, "cup and handle", "stop-loss". Same small-to-big
parent expansion and ``Hit`` shape as the dense retriever, so the two merge cleanly (RRF).

An off-topic query yields an empty tsquery ⇒ no rows, which is the relevance floor for free.
"""

from __future__ import annotations

import uuid

from sqlalchemy import func, select

from app.core.db_engine import db_manager
from app.models.central.book import BookChunk, BookDocument, BookSection
from app.services.rag.retrieval.base import Hit


class SparseRetriever:
    """Config name ``bm25``/``sparse``. Doesn't embed — no provider/key needed."""

    def __init__(self, *, tenant_id: uuid.UUID | None = None) -> None:
        self._tenant_id = tenant_id  # unused; kept for a uniform retriever signature

    async def search(self, query: str, *, k: int, min_score: float) -> list[Hit]:
        if not query.strip():
            return []
        # websearch_to_tsquery tolerates free-text (quotes, OR, -) and returns empty for gibberish.
        tsquery = func.websearch_to_tsquery("english", query)
        rank = func.ts_rank_cd(BookChunk.tsv, tsquery)
        stmt = (
            select(
                BookChunk.id, BookChunk.document_id, BookChunk.title, BookChunk.synopsis,
                BookChunk.concept, BookChunk.tags, BookChunk.content, BookSection.text.label("parent_text"),
                BookSection.chapter, BookDocument.title.label("book_title"),
                BookDocument.author, BookDocument.published_year, rank.label("rank"),
            )
            .join(BookSection, BookChunk.section_id == BookSection.id, isouter=True)
            .join(BookDocument, BookChunk.document_id == BookDocument.id)
            .where(
                BookDocument.status == "ready", BookDocument.deleted_at.is_(None),
                BookChunk.tsv.op("@@")(tsquery),
            )
            .order_by(rank.desc())
            .limit(k)
        )
        async with db_manager.get_session() as s:
            rows = (await s.execute(stmt)).all()
        return [
            Hit(
                unit_id=str(r.id), document_id=str(r.document_id),
                score=round(float(r.rank), 6), title=r.title, synopsis=r.synopsis,
                concepts=(r.tags or ([r.concept] if r.concept else [])), content=r.content,
                parent_text=r.parent_text or r.content,
                book_title=r.book_title, author=r.author, era=r.published_year, chapter=r.chapter,
            )
            for r in rows
        ]
