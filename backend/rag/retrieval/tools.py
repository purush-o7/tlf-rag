"""Standalone, parameter-driven book-corpus retrievers — the plug-and-play primitives the AI calls
as tools (MCP-style).

They do NOT frame or decide *what* to retrieve; the caller passes a query (plus optional lens / tags
/ k) and gets ranked results back. Two composable tools:

- ``retrieve_tags``     — nearest canonical concepts from ``knowledge.tag_vocab`` (vocabulary
  resolution: "what does the corpus call this?", optionally within one lens).
- ``retrieve_concepts`` — nearest concept-units from ``knowledge.book_chunks``. It can blend the
  tag centroid into the query vector, but ``enrich`` now defaults to 0.0 because that MEASURED WORSE
  on every lens (see below); tags still matter — they are what the caller resolves a situation into,
  and they are recorded for attribution.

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
                # `lens` may now be a LIST of shelves; the column is String(40). Joining keeps the
                # attribution readable and joinable. Passing the raw list made asyncpg reject every
                # attribution write ("expected str, got list") from d69ee17 until this was caught in
                # the logs — silently, because this whole function is best-effort.
                purpose=purpose, query=(query or "")[:500],
                # Capped at the column width: a 7-shelf join is ~85 chars and would fail the same
                # way, just later. The COMPLETE per-chunk lenses live in chunks.items[].lens (JSONB),
                # so this column only carries a coarse label for grouping.
                lens=((",".join(lens)[:40] if isinstance(lens, (list, tuple)) else lens) or None),
                tags={"tags": list(tags)} if tags else None,
                k=k, candidates=candidates, returned=len(picked),
                books=sorted(agg.values(), key=lambda x: x["best_rank"]) or None,
                chunks={"items": chunks} or None))
            await s.commit()
    except Exception as exc:  # noqa: BLE001
        # WARNING, not INFO: this is the corpus-contribution telemetry, and a silent INFO let a
        # type regression run for two days unnoticed.
        logger.warning("rag attribution log skipped: %s", exc)


async def retrieve_concepts(
    query: str, *, lens: "str | list[str] | None" = None, tags: list[str] | None = None, k: int = 6,
    # enrich=0.0: tag-centroid blending measured WORSE on all 10 lenses, monotonically, on a
    # 99-pair per-lens gold set (scripts/tune_retrieval.py, research/data/goldset/). MRR at
    # enrich 0.0 -> 2.0: trend-framework 1.000 -> 0.778, india-context 0.833 -> 0.300,
    # price-action 0.800 -> 0.600. Flat below 0.5 (cos(blended, original) = 0.95, so it was
    # near-inert at the old default) and harmful above. Kept as a parameter, not deleted, so the
    # finding stays falsifiable — raise it only against a fresh sweep.
    enrich: float = 0.0, purpose: str = "unknown",
) -> list[dict]:
    """Semantic search over the book concept-units: an optional lens restriction → a relevance FLOOR
    (so an off-topic query returns nothing, not k nearest-but-irrelevant chunks) → a wide candidate
    pull → a Voyage cross-encoder RERANK down to k → dedup, each carrying its small-to-big parent
    context. Degrades gracefully: no Voyage key ⇒ keep the floored dense order.

    ``lens`` takes one shelf name or a list of them. **Pass it when the caller KNOWS which shelves it
    wants; never pass a guess.** Measured on the 99-pair per-lens gold set:

        lens filter      recall@5    MRR   top-1   dense stage
        off                 0.929  0.862   0.808       70.0 ms
        inferred (tags)     0.697  0.662   0.626       45.8 ms
        oracle (true)       0.949  0.918   0.889       15.3 ms

    Filtering on the right lens is both MORE accurate (+0.056 MRR) and 4.6x faster. Filtering on an
    inferred lens is far worse (-0.200) — and all of that gap is the cost of guessing (+0.256 oracle
    vs inferred), because deriving the lens from a tag vote is only 29% correct, 24% outright wrong and
    46% abstaining, and a wrong guess HARD-EXCLUDES the right chunk with no way to recover it.

    So: analyze()'s legs pass their declared intent (the risk leg asks for risk material — that is
    knowledge, not inference). Nothing infers a lens at runtime."""
    q = (query or "").strip()
    if not q:
        return []
    qvec = [float(x) for x in await _embed(q)]

    # Skip the centroid fetch entirely at enrich<=0 — it would load the tag vectors only to
    # multiply them by zero. `tags` still flows through to _log_attribution either way.
    if tags and enrich > 0:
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
        # one shelf or several — a set keeps the speed/accuracy win without over-narrowing when a
        # caller legitimately spans neighbours (risk theory and behavioural bias, say).
        shelves = [lens] if isinstance(lens, str) else list(lens)
        stmt = stmt.where(BookChunk.lens.in_(shelves))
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
