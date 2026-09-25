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
comparable, and read the shared global corpus. The embedding key is the operator-global key.
"""

from __future__ import annotations

from sqlalchemy import select, text

import logging

from app.core.db_engine import db_manager
from app.core.settings import settings
from app.models.central.book import BookChunk, BookDocument, BookSection
from app.models.central.knowledge_vocab import TagVocab
from app.services.embeddings.service import embedding_service
from app.services.rag.retrieval.rerank import rerank_scores

logger = logging.getLogger(__name__)


async def _embed(query: str) -> list[float]:
    return await embedding_service.embed_query(
        query, provider=settings.book_embedding_provider,
        model=settings.book_embedding_model)


async def retrieve_tags(
    query: str, *, lens: str | None = None, k: int = 8,
) -> list[dict]:
    """Resolve the nearest canonical tags for a phrase (optionally restricted to one lens)."""
    q = (query or "").strip()
    if not q:
        return []
    qvec = await _embed(q)
    dist = TagVocab.embedding.cosine_distance(qvec)
    stmt = select(TagVocab.canonical, TagVocab.lens, dist.label("d"))
    if lens:
        stmt = stmt.where(TagVocab.lens == lens)
    stmt = stmt.order_by(dist).limit(k)
    async with db_manager.get_session() as s:
        rows = (await s.execute(stmt)).all()
    return [{"tag": r.canonical, "lens": r.lens, "score": round(1 - float(r.d), 4)} for r in rows]


# Per-chunk content backstop — concept-units are already distilled, so this rarely binds; it just
# caps a pathologically long unit from dominating the tool result.
_MAX_CONTENT_CHARS = 1200
_MAX_CONTEXT_CHARS = 900   # small-to-big parent section, tightly capped so context doesn't bloat tokens
_EF_SEARCH = 100          # widen HNSW's candidate list before the floor+rerank (default 40 caps recall)


async def _log_attribution(*, query: str, lens, tags, k: int, purpose: str,
                           candidates: int, picked: list) -> None:
    """Record which books the surviving chunks came from. Best-effort: telemetry must never break a
    retrieval, and it is written AFTER the payload is built so it cannot alter what the model sees."""
    from app.models.central.book import RagRetrievalLog
    try:
        # Per-chunk detail: what the retrieved unit ACTUALLY carries, so we can ask whether a
        # lens/tag-routed query landed on matching material or merely on nearby vectors.
        chunks = [{"chunk_id": str(r.id), "lens": r.lens,
                   "tags": list(r.chunk_tags or [])[:12],
                   "rank": i, "distance": round(float(getattr(r, "d", 0) or 0), 4)}
                  for i, r in enumerate(picked)]
        agg: dict = {}
        for rank, r in enumerate(picked):
            did = str(getattr(r, "document_id", "") or "")
            if not did:
                continue
            b = agg.setdefault(did, {"document_id": did,
                                     "title": getattr(r, "book_title", None),
                                     "chunks": 0, "best_rank": rank,
                                     "best_distance": float(getattr(r, "d", 0) or 0)})
            b["chunks"] += 1
            b["best_rank"] = min(b["best_rank"], rank)
            b["best_distance"] = min(b["best_distance"], float(getattr(r, "d", 0) or 0))
        async with db_manager.get_session() as s:
            s.add(RagRetrievalLog(
                purpose=purpose, query=(query or "")[:500], lens=lens,
                tags={"tags": list(tags)} if tags else None,
                k=k, candidates=candidates, returned=len(picked),
                books=sorted(agg.values(), key=lambda x: x["best_rank"]) or None,
                chunks={"items": chunks} or None))
            await s.commit()
    except Exception as exc:  # noqa: BLE001
        logger.info("rag attribution log skipped: %s", exc)


async def retrieve_concepts(
    query: str, *, lens: str | None = None, tags: list[str] | None = None, k: int = 6,
    enrich: float = 0.5, purpose: str = "unknown",
) -> list[dict]:
    """Semantic search over the book concept-units, now on the FULL retrieval quality bar:
    tag-centroid query enrichment (unique to this path) → a relevance FLOOR (so an off-topic query
    returns nothing, not k nearest-but-irrelevant chunks) → a wide candidate pull → a Voyage
    cross-encoder RERANK down to k → dedup, each carrying its small-to-big parent context. Optional
    ``lens`` filter. Degrades gracefully: no Voyage key ⇒ keep the floored dense order."""
    q = (query or "").strip()
    if not q:
        return []
    qvec = [float(x) for x in await _embed(q)]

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

    floor = float(settings.book_min_score)
    candidate_k = max(k * 4, int(settings.book_rerank_candidate_k))
    dist = BookChunk.embedding.cosine_distance(qv)
    # Pull a WIDE, floored candidate set with the parent section (small-to-big); BookDocument gates
    # ready/non-deleted status only. The floor drops anything below the similarity bar up front.
    stmt = (
        select(BookChunk.id, BookChunk.concept, BookChunk.content, BookChunk.lens,
               BookChunk.document_id, BookDocument.title.label("book_title"),
               BookChunk.tags.label("chunk_tags"),
               BookSection.text.label("parent_text"), dist.label("d"))
        .join(BookSection, BookChunk.section_id == BookSection.id, isouter=True)
        .join(BookDocument, BookChunk.document_id == BookDocument.id)
        .where(BookDocument.status == "ready", BookDocument.deleted_at.is_(None))
    )
    if lens:
        stmt = stmt.where(BookChunk.lens == lens)
    if floor > 0:  # similarity ≥ floor ⟺ cosine_distance ≤ 1 - floor
        stmt = stmt.where(dist <= 1 - floor)
    stmt = stmt.order_by(dist).limit(candidate_k)
    async with db_manager.get_session() as s:
        try:
            await s.execute(text(f"SET LOCAL hnsw.ef_search = {_EF_SEARCH}"))
        except Exception:  # noqa: BLE001 — recall tuning only; never fail the query on it
            pass
        rows = (await s.execute(stmt)).all()
    if not rows:
        return []

    # Stage 2 — cross-encoder rerank the floored candidates down to k by true (query, unit) relevance
    # (the dense stage is only approximate). Reranks against the ORIGINAL query text; on no key / API
    # error rerank_scores returns [] and we keep the floored dense order.
    order = await rerank_scores(q, [(r.content or "") for r in rows], top_k=k)
    picked = [rows[i] for i, _ in order if 0 <= i < len(rows)] if order else list(rows[:k])

    # Deliberately lean: NO book_title/author/era/score (the concepts are the engine's own reasoning
    # material, not quotable sources — synthesise, never cite). Dedup by unit, cap the unit content,
    # and attach the parent section as `context` only when it genuinely extends the unit.
    seen: set[str] = set()
    out: list[dict] = []
    contrib: list = []          # the rows that actually reach the answer — what we attribute
    for r in picked:
        uid = str(r.id)
        if uid in seen:
            continue
        seen.add(uid)
        item = {"concept": r.concept, "content": (r.content or "")[:_MAX_CONTENT_CHARS], "lens": r.lens}
        parent = r.parent_text or ""
        if parent and parent != (r.content or ""):
            item["context"] = parent[:_MAX_CONTEXT_CHARS]
        out.append(item)
        contrib.append(r)
        if len(out) >= k:
            break
    await _log_attribution(query=q, lens=lens, tags=tags, k=k, purpose=purpose,
                           candidates=len(rows), picked=contrib)
    return out
