"""Turn a SearchResult into plain JSON-ready dicts (shared by the search and ask endpoints)."""

from __future__ import annotations

from app.modules.retrieval.index import CorpusIndex
from app.modules.retrieval.service import SearchResult


def hit_dict(index: CorpusIndex, rank: int, hit, *, excerpt_chars: int = 1200) -> dict:
    u = index.units[hit.row]
    book = index.books.get(u.book)
    content = u.content.strip()
    return {
        "rank": rank,
        "id": u.id,
        "book": u.book,
        "book_title": book.title if book else u.book,
        "author": book.author if book else "",
        "year": book.year if book else None,
        "chapter": u.chapter,
        "title": u.title,
        "concept": u.concept,
        "category": u.category,
        "synopsis": u.synopsis,
        "excerpt": content[:excerpt_chars] + ("…" if len(content) > excerpt_chars else ""),
        "tags": u.tags[:12],
        "lens": hit.lens,
        "score": round(hit.score, 5),
        "rerank_score": None if hit.rerank_score is None else round(hit.rerank_score, 4),
    }


def result_dict(index: CorpusIndex, r: SearchResult) -> dict:
    return {
        "query": r.query,
        "mode": r.mode,
        "rerank": r.rerank,
        "questions": [{"question": q["question"],
                       "tags": [{"tag": tag, "passages": n} for tag, n in q["tags"]]} for q in r.questions],
        "lenses": [{"lens": t.lens, "phrase": t.phrase, "weight": t.weight, "share": round(t.share, 3),
                    "resolved_tags": [{"tag": tag, "similarity": round(s, 3)} for tag, s in t.resolved]}
                   for t in r.lenses],
        "not_covered": r.not_covered,
        "hits": [hit_dict(index, i + 1, h) for i, h in enumerate(r.hits)],
        "timings_ms": r.timings_ms,
    }
