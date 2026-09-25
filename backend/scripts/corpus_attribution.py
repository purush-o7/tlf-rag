"""Which books in the corpus actually earn their place?

Reads knowledge.rag_retrieval_log (written server-side by retrieve_concepts; the model never sees
book identity). Answers: which books reach answers, which never get retrieved, which lens each
subsystem pulls on, and whether a book's share of the corpus matches its share of the answers.

A book with many chunks and no retrievals is dead weight — it dilutes the index and costs embedding
spend for nothing.
"""
import asyncio, os, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

_APP = "/algobase/backend_ma"; os.chdir(_APP); sys.path.insert(0, _APP)
from app.core.db_engine import db_manager
from app.core.redis_client import redis_manager
from sqlalchemy import func, select

DAYS = int(os.environ.get("DAYS", "90"))


async def main():
    await db_manager.initialize(); await redis_manager.initialize()
    from app.models.central.book import BookChunk, BookDocument, RagRetrievalLog

    since = datetime.now(timezone.utc) - timedelta(days=DAYS)
    async with db_manager.get_session() as s:
        logs = (await s.execute(select(RagRetrievalLog).where(
            RagRetrievalLog.created_at >= since))).scalars().all()
        corpus = (await s.execute(
            select(BookDocument.id, BookDocument.title, BookDocument.author,
                   func.count(BookChunk.id))
            .join(BookChunk, BookChunk.document_id == BookDocument.id, isouter=True)
            .where(BookDocument.deleted_at.is_(None))
            .group_by(BookDocument.id, BookDocument.title, BookDocument.author))).all()

    total_chunks = sum(c[3] for c in corpus) or 1
    print(f"\n  corpus: {len(corpus)} books, {total_chunks:,} chunks")
    print(f"  retrievals logged in the last {DAYS}d: {len(logs)}\n")
    if not logs:
        print("  Nothing recorded yet — attribution starts from the first retrieval after deploy.")
        print("  Ask the AI a question that needs the corpus, then re-run.")
        return

    hits = defaultdict(lambda: {"retrievals": 0, "chunks": 0, "best_rank": 99, "dists": []})
    for lg in logs:
        for b in (lg.books or []):
            h = hits[b["document_id"]]
            h["retrievals"] += 1
            h["chunks"] += b.get("chunks", 0)
            h["best_rank"] = min(h["best_rank"], b.get("best_rank", 99))
            if b.get("best_distance") is not None:
                h["dists"].append(b["best_distance"])

    total_ret = sum(h["retrievals"] for h in hits.values()) or 1
    print(f"  {'book':46s} {'chunks':>7s} {'%corpus':>8s} {'used':>6s} {'%answers':>9s} {'lift':>6s}")
    print("  " + "-" * 94)
    rows = []
    for did, title, author, nch in corpus:
        h = hits.get(str(did))
        share_c = nch / total_chunks * 100
        share_a = (h["retrievals"] / total_ret * 100) if h else 0.0
        rows.append((share_a, title, author, nch, share_c, h))
    for share_a, title, author, nch, share_c, h in sorted(rows, key=lambda x: -x[0]):
        lift = (share_a / share_c) if share_c else 0
        flag = "" if h else "   <- NEVER RETRIEVED"
        print(f"  {str(title)[:46]:46s} {nch:7,d} {share_c:7.1f}% "
              f"{(h['retrievals'] if h else 0):6d} {share_a:8.1f}% {lift:5.2f}x{flag}")

    dead = [r for r in rows if not r[5]]
    if dead:
        print(f"\n  {len(dead)} book(s) never retrieved, holding "
              f"{sum(r[3] for r in dead):,} chunks ({sum(r[4] for r in dead):.1f}% of the index)")
    print("\n  lift = share of answers / share of corpus. >1 means the book punches above its size;")
    print("  <1 means it is over-represented in the index relative to what it contributes.")

    print(f"\n  === by subsystem ===")
    for p, n in Counter(l.purpose for l in logs).most_common():
        print(f"    {p:18s} {n:5d} retrievals")
    lenses = Counter(l.lens for l in logs if l.lens)
    if lenses:
        print(f"\n  === lens usage ===")
        for l, n in lenses.most_common(8):
            print(f"    {str(l):18s} {n:5d}")

    miss = [l for l in logs if not l.books]
    print(f"\n  retrievals that returned NOTHING: {len(miss)}/{len(logs)} "
          f"({len(miss)/len(logs)*100:.0f}%) — the relevance floor rejecting off-topic queries")


asyncio.run(main())
