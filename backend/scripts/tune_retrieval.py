"""Tune retrieval settings against per-lens curated gold sets.

"It changes the results" is not evidence of improvement. This builds one labelled gold set PER
retrieval lens (query -> the unit it was written from), then replays the real dense+floor+rerank
path at each setting and scores recall@k / MRR / top-1 per lens and in aggregate.

Why per lens: a single blended score can hide opposite effects. A setting that helps price-action
and hurts options averages out to "no change", and the feature gets deleted on a number that could
not see it. Per-lens scoring makes the disagreement visible — and permits a per-lens setting.

Queries are generated in the shape analyze() actually sends (a chart-situation KEYWORD BAG from
_lens_query), not as well-formed questions. Questions carry their own disambiguating keywords, which
biases the measurement against tag enrichment — precisely the thing under test.

  --build           regenerate the gold sets (LLM calls; writes research/data/goldset/<lens>.json)
  --per N           pairs to propose per lens when building (default 8)
  --lens a,b        restrict to these lenses
  --style question  generate questions instead of production-shaped keyword bags
"""
import asyncio, json, os, pathlib, sys, uuid
from collections import Counter

_APP = "/algobase/backend_ma"; os.chdir(_APP); sys.path.insert(0, _APP)
from app.core.db_engine import db_manager
from app.core.redis_client import redis_manager
from sqlalchemy import func, select, text

GOLD_DIR = pathlib.Path("/algobase/backend_ma/research/data/goldset")
BUILD = "--build" in sys.argv
PER_LENS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--per=")), "8"))
# "keywords" matches what analyze() actually sends; "question" is the old, unrealistic shape.
STYLE = next((a.split("=")[1] for a in sys.argv if a.startswith("--style=")), "keywords")
ONLY = [s for s in next((a.split("=")[1] for a in sys.argv if a.startswith("--lens=")), "").split(",") if s]
ENRICH_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
_EMB: dict = {}; _TAGS: dict = {}; _CEN: dict = {}   # identical across variants


# Which lenses to cover, and in what proportion, is measured from knowledge.rag_retrieval_log
# when there is traffic in it. Until the engine's gate reopens that table holds only probe rows, so
# fall back to the lens list the corpus actually carries, largest first.
_FALLBACK_LENSES = ["price-action", "risk", "india-context", "trend-framework",
                    "indicator", "chart-pattern", "trader-psychology", "options"]


# Purposes written by diagnostics rather than by the product. Left in, they let a probe steer which
# lenses get gold sets — the measurement contaminating what it measures. (Seen: a probe run swapped
# `options` for `candlestick` in the lens list.)
_SYNTHETIC = ("probe", "verify", "ab_", "lensq", "tune")


async def observed_lenses() -> list[str]:
    from app.models.central.book import BookChunk, RagRetrievalLog
    async with db_manager.get_session() as s:
        logs = (await s.execute(select(RagRetrievalLog.chunks).where(
            RagRetrievalLog.chunks.isnot(None),
            *[RagRetrievalLog.purpose.notlike(f"{p}%") for p in _SYNTHETIC]))).scalars().all()
    seen = Counter(it.get("lens") for c in logs for it in (c or {}).get("items", []) if it.get("lens"))
    if seen:
        return [l for l, _ in seen.most_common(10)]
    async with db_manager.get_session() as s:
        rows = (await s.execute(select(BookChunk.lens, func.count(BookChunk.id).label("n"))
                                .where(BookChunk.lens.isnot(None))
                                .group_by(BookChunk.lens)
                                .order_by(func.count(BookChunk.id).desc()).limit(10))).all()
    return [r.lens for r in rows] or _FALLBACK_LENSES


async def build_goldsets(lenses: list[str]) -> dict[str, list]:
    from app.services.rag.eval.goldset import propose_goldset, save_lens_goldset
    out: dict[str, list] = {}
    for lens in lenses:
        try:
            # draw corpus-wide for this lens, not from whichever book happens to be longest
            got = await propose_goldset(None, n=PER_LENS, lens=lens, style=STYLE)
        except Exception as e:
            print(f"    {lens:22s} FAILED {str(e)[:52]}")
            continue
        # propose_goldset returns the true lens per pair and drops ids it did not sample
        kept = [g for g in got if g.lens == lens]
        path = save_lens_goldset(GOLD_DIR, lens, kept, style=STYLE)
        books = len({g.book for g in kept if g.book})
        print(f"    {lens:22s} {len(kept):2d} pairs from {books} book(s) -> {path.name}")
        if kept:
            out[lens] = kept
    return out


async def run_variant(gold, *, enrich: float, use_lens=False, k: int = 5, timing: dict | None = None):
    """Replay the production path (embed -> optional tag centroid -> floor -> rerank) per setting.

    ``use_lens`` is False | "inferred" | "oracle" (True == "inferred", kept for older callers).
    The oracle arm answers the question a plain A/B cannot: is a lens filter harmful *in principle*,
    or only because the lens has to be GUESSED? Oracle filters on the pair's known-true lens — an
    upper bound no runtime inference can beat.
    """
    from app.core.settings import settings
    from app.models.central.book import BookChunk, BookDocument, BookSection
    from app.models.central.knowledge_vocab import TagVocab
    from app.services.rag.retrieval.rerank import rerank_scores
    from app.services.rag.retrieval.tools import _EF_SEARCH, _embed
    from app.services.rag.retrieval import retrieve_tags

    recall = rr = top1 = 0.0
    for g in gold:
        q = g.query
        if q not in _EMB:                       # identical across every variant — compute once
            _EMB[q] = [float(x) for x in await _embed(q)]
        qvec = list(_EMB[q])
        mode = "inferred" if use_lens is True else (use_lens or "off")
        lens = None
        if mode == "oracle":
            lens = getattr(g, "lens", None)
        if enrich > 0 or mode == "inferred":
            if q not in _TAGS:
                _TAGS[q] = await retrieve_tags(q, k=8)
            tags = _TAGS[q]
            if mode == "inferred" and tags:              # dominant lens, only when the vote is clear
                c = Counter(t["lens"] for t in tags if t.get("lens"))
                if c:
                    top, n = c.most_common(1)[0]
                    if n / sum(c.values()) >= 0.6:
                        lens = top
            if enrich > 0 and tags:
                key = tuple(sorted(t["tag"] for t in tags))
                if key not in _CEN:
                    async with db_manager.get_session() as s:
                        tv = (await s.execute(select(TagVocab.embedding).where(
                            TagVocab.canonical.in_(list(key))))).scalars().all()
                    _CEN[key] = ([sum(float(v[i]) for v in tv) / len(tv)
                                  for i in range(len(qvec))] if tv else None)
                cen = _CEN[key]
                if cen:
                    qvec = [qvec[i] + enrich * cen[i] for i in range(len(qvec))]
        nrm = sum(x * x for x in qvec) ** 0.5
        qv = [x / nrm for x in qvec] if nrm else qvec

        dist = BookChunk.embedding.cosine_distance(qv)
        stmt = (select(BookChunk.id, BookChunk.content, dist.label("d"))
                .join(BookDocument, BookChunk.document_id == BookDocument.id)
                .where(BookDocument.status == "ready", BookDocument.deleted_at.is_(None)))
        if lens:
            stmt = stmt.where(BookChunk.lens == lens)
        floor = float(settings.book_min_score)
        if floor > 0:
            stmt = stmt.where(dist <= 1 - floor)
        stmt = stmt.order_by(dist).limit(max(k * 4, int(settings.book_rerank_candidate_k)))
        import time as _t
        _t0 = _t.perf_counter()
        async with db_manager.get_session() as s:
            try:
                await s.execute(text(f"SET LOCAL hnsw.ef_search = {_EF_SEARCH}"))
            except Exception:
                pass
            rows = (await s.execute(stmt)).all()
        if timing is not None:
            timing.setdefault("dense_ms", []).append((_t.perf_counter() - _t0) * 1000)
            timing.setdefault("candidates", []).append(len(rows))
        if not rows:
            continue
        order = await rerank_scores(q, [(r.content or "") for r in rows], top_k=k)
        picked = [rows[i] for i, _ in order if 0 <= i < len(rows)] if order else list(rows[:k])
        ranks = [i for i, r in enumerate(picked)
                 if (g.expected_unit_id and str(r.id) == g.expected_unit_id)
                 or (g.expected_substring and g.expected_substring.lower() in (r.content or "").lower())]
        if ranks:
            recall += 1; rr += 1 / (ranks[0] + 1)
            if ranks[0] == 0:
                top1 += 1
    n = len(gold) or 1
    return recall / n, rr / n, top1 / n


async def main():
    await db_manager.initialize(); await redis_manager.initialize()
    from app.services.rag.eval.goldset import load_lens_goldsets

    lenses = ONLY or await observed_lenses()
    if BUILD:
        print("  building per-lens gold sets (LLM calls)…")
        sets = await build_goldsets(lenses)
    else:
        sets = load_lens_goldsets(GOLD_DIR, lenses=ONLY or None)
    if not sets:
        print(f"  no gold sets under {GOLD_DIR} — run with --build"); return

    total = sum(len(v) for v in sets.values())
    print(f"\n  scoring {total} pairs across {len(sets)} lenses (style={STYLE})\n")

    # variant -> {lens: (recall, mrr, top1)}
    grid = [(e, l) for l in (False, True) for e in ENRICH_GRID]
    results: dict = {}
    for enrich, use_lens in grid:
        per = {}
        for lens, gold in sets.items():
            per[lens] = await run_variant(gold, enrich=enrich, use_lens=use_lens)
        results[(enrich, use_lens)] = per

    def agg(per):                       # weight each lens by its pair count
        n = sum(len(sets[l]) for l in per) or 1
        return tuple(sum(per[l][i] * len(sets[l]) for l in per) / n for i in range(3))

    print("  ── aggregate (pair-weighted) ──")
    print(f"   {'enrich':>7s} {'lens':>6s} {'recall@5':>9s} {'MRR':>7s} {'top-1':>7s}")
    print("  " + "-" * 42)
    best = max(results, key=lambda kv: agg(results[kv])[1])
    for key in grid:
        r, m, t1 = agg(results[key])
        mark = "  <-" if key == best else ""
        print(f"   {key[0]:7.2f} {str(key[1]):>6s} {r:9.3f} {m:7.3f} {t1:7.3f}{mark}")
    print(f"\n  best aggregate: enrich={best[0]}  lens_filter={best[1]}")

    # Per-lens detail at lens_filter=False, and each lens's own best enrich. If the per-lens winners
    # disagree with the aggregate winner, a single global value is leaving something on the table.
    print("\n  ── MRR by lens, across enrich (lens_filter=False) ──")
    hdr = "".join(f"{e:>7.2f}" for e in ENRICH_GRID)
    print(f"   {'lens':22s} {'n':>3s}{hdr}   own best")
    print("  " + "-" * (30 + 7 * len(ENRICH_GRID) + 10))
    disagree = []
    for lens in sets:
        row = [results[(e, False)][lens][1] for e in ENRICH_GRID]
        own = ENRICH_GRID[max(range(len(row)), key=lambda i: row[i])]
        if own != best[0]:
            disagree.append((lens, own))
        cells = "".join(f"{v:7.3f}" for v in row)
        print(f"   {lens:22s} {len(sets[lens]):3d}{cells}   {own:.2f}")

    print("\n  ── does the lens filter help any single lens? (MRR delta at each lens's best enrich) ──")
    for lens in sets:
        row = [results[(e, False)][lens][1] for e in ENRICH_GRID]
        i = max(range(len(row)), key=lambda j: row[j])
        with_lens = results[(ENRICH_GRID[i], True)][lens][1]
        d = with_lens - row[i]
        verdict = "helps" if d > 0.02 else ("hurts" if d < -0.02 else "no effect")
        print(f"   {lens:22s} {row[i]:6.3f} -> {with_lens:6.3f}  ({d:+.3f})  {verdict}")

    if disagree:
        pl = {l: results[(e, False)][l][1] for l, e in disagree}
        gl = {l: results[(best[0], False)][l][1] for l, _ in disagree}
        lift = sum(pl[l] - gl[l] for l in pl) / len(pl)
        print(f"\n  {len(disagree)} lens(es) prefer a different enrich than the global winner:")
        for l, e in disagree:
            print(f"    {l:22s} wants {e:.2f} (MRR {pl[l]:.3f} vs {gl[l]:.3f} at global {best[0]:.2f})")
        print(f"  mean MRR left on the table by one global value: {lift:+.3f}")
    else:
        print(f"\n  every lens agrees with the global winner (enrich={best[0]}) — one value is enough")

    print("\n  (recall@5 = expected unit anywhere in top-5; MRR rewards ranking it first)")
    await db_manager.close()


asyncio.run(main())
