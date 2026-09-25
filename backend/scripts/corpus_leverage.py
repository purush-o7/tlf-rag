"""Is the corpus actually leveraged, and is lens/tag routing hitting the right material?

Book attribution says WHICH book answered. This asks whether the routing machinery earns its place:

  1. Lens targeting   — do retrieved units carry the lens the query was routed to?
  2. Tag coverage     — how much of the canonical vocabulary ever routes anywhere?
  3. Concentration    — is the same handful of units answering everything?
  4. Rerank value     — does the cross-encoder reorder the dense result, or rubber-stamp it?
  5. Enrichment A/B   — does passing tags change what comes back, or is it decorative?

(5) issues live retrievals, so it is opt-in: pass --ab.
"""
import asyncio, os, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

_APP = "/algobase/backend_ma"; os.chdir(_APP); sys.path.insert(0, _APP)
from app.core.db_engine import db_manager
from app.core.redis_client import redis_manager
from sqlalchemy import func, select

DAYS = int(os.environ.get("DAYS", "90"))
AB = "--ab" in sys.argv


async def main():
    await db_manager.initialize(); await redis_manager.initialize()
    from app.models.central.book import BookChunk, RagRetrievalLog
    from app.models.central.knowledge_vocab import LensDef, TagVocab

    since = datetime.now(timezone.utc) - timedelta(days=DAYS)
    async with db_manager.get_session() as s:
        logs = (await s.execute(select(RagRetrievalLog).where(
            RagRetrievalLog.created_at >= since))).scalars().all()
        vocab = (await s.execute(select(TagVocab.canonical, TagVocab.lens))).all()
        lenses = (await s.execute(select(LensDef.slug))).scalars().all()
        corpus_lens = (await s.execute(
            select(BookChunk.lens, func.count()).group_by(BookChunk.lens))).all()

    detailed = [l for l in logs if l.chunks]
    print(f"\n  {len(logs)} retrievals in {DAYS}d, {len(detailed)} with per-unit detail")
    print(f"  vocabulary: {len(vocab):,} canonical tags across {len(lenses)} lenses")
    if not detailed:
        print("\n  No per-unit detail yet — that lands on retrievals after this deploy.")
        print("  Run scripts/corpus_attribution.py for book-level attribution meanwhile.")
        if not AB:
            return

    if detailed:
        # ---------------------------------------------------------------- 1. lens targeting
        print("\n  === 1. LENS TARGETING ===")
        filtered = [l for l in detailed if l.lens]
        if filtered:
            ok = sum(1 for l in filtered
                     for it in l.chunks["items"] if it.get("lens") == l.lens)
            tot = sum(len(l.chunks["items"]) for l in filtered)
            print(f"    lens-filtered retrievals: {len(filtered)} "
                  f"-> {ok}/{tot} units carry the requested lens ({ok/max(tot,1)*100:.0f}%)")
        else:
            print("    no lens-filtered retrievals yet (callers pass lens=None)")
        spread = Counter(it.get("lens") for l in detailed for it in l.chunks["items"])
        print("    lens distribution of everything retrieved (vs its share of the corpus):")
        corpus_tot = sum(n for _, n in corpus_lens) or 1
        cmap = {ln: n for ln, n in corpus_lens}
        for ln, n in spread.most_common(8):
            share_c = cmap.get(ln, 0) / corpus_tot * 100
            share_r = n / sum(spread.values()) * 100
            lift = share_r / share_c if share_c else 0
            print(f"      {str(ln)[:26]:26s} {share_r:5.1f}% of answers vs {share_c:5.1f}% of corpus"
                  f"   {lift:4.2f}x")

        # ---------------------------------------------------------------- 2. tag coverage
        print("\n  === 2. TAG COVERAGE ===")
        seen = Counter(t for l in detailed for it in l.chunks["items"] for t in (it.get("tags") or []))
        canon = {c for c, _ in vocab}
        hit = seen.keys() & canon
        print(f"    canonical tags that ever appeared on a retrieved unit: "
              f"{len(hit):,}/{len(canon):,} ({len(hit)/max(len(canon),1)*100:.1f}%)")
        print(f"    most-retrieved tags: {', '.join(t for t,_ in seen.most_common(8))}")
        off = seen.keys() - canon
        if off:
            print(f"    ⚠ {len(off)} tag(s) on chunks are NOT in the canonical vocabulary "
                  f"(e.g. {', '.join(list(off)[:4])}) — normalisation gap")

        # ---------------------------------------------------------------- 3. concentration
        print("\n  === 3. CONCENTRATION ===")
        units = Counter(it["chunk_id"] for l in detailed for it in l.chunks["items"])
        tot_u = sum(units.values())
        top = units.most_common(5)
        top_share = sum(n for _, n in top) / max(tot_u, 1) * 100
        print(f"    {len(units):,} distinct units served {tot_u} slots; "
              f"top 5 units = {top_share:.0f}% of all slots")
        print(f"    repeat rate: {sum(1 for v in units.values() if v > 1)}/{len(units)} units "
              f"retrieved more than once")

        # ---------------------------------------------------------------- 4. rerank value
        print("\n  === 4. RERANK VALUE ===")
        disp = []
        for l in detailed:
            ds = [it["distance"] for it in l.chunks["items"]]
            inv = sum(1 for i in range(len(ds) - 1) if ds[i] > ds[i + 1])
            disp.append(inv / max(len(ds) - 1, 1))
        if disp:
            m = sum(disp) / len(disp)
            print(f"    mean out-of-dense-order pairs after rerank: {m*100:.0f}%")
            print("    0% = the cross-encoder agreed with dense order (it is not earning its cost);"
                  "\n    high = dense retrieval alone would have picked differently")

    # ---------------------------------------------------------------- 5. enrichment A/B
    if AB:
        print("\n  === 5. TAG-ENRICHMENT A/B (live retrievals) ===")
        from app.services.rag.retrieval import retrieve_concepts, retrieve_tags
        qs = ["where should a stop go on a volatile breakout?",
              "how do professionals handle a losing streak?",
              "what does declining volume on a rally mean?",
              "momentum versus mean reversion: when does each work?"]
        for q in qs:
            tags = await retrieve_tags(q, k=8)
            names = [t["tag"] for t in tags]
            plain = await retrieve_concepts(q, k=5, purpose="ab_plain")
            rich = await retrieve_concepts(q, tags=names or None, k=5, purpose="ab_tagged")
            a = {c["concept"] for c in plain}
            b = {c["concept"] for c in rich}
            ov = len(a & b) / max(len(a | b), 1) * 100
            print(f"    {q[:46]:46s} overlap {ov:3.0f}%  tags={', '.join(names[:3])}")
        print("    100% overlap = tag enrichment changes nothing; low = it genuinely re-steers")


asyncio.run(main())
