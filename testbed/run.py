"""Testbed harness — run scenarios through TWO retrieval paths and compare:

  A) PLAIN semantic: embed the raw situation → top-k units.
  B) LENS + TAG: AI frames per lens → per-lens embed → resolve tags (in-lens) → retrieve units
     across lenses (semantic within each lens's category, boosted by resolved-tag overlap).

Prints, per scenario: the AI's lens framing, the resolved tags per lens, and the top units from
each path — so we can eyeball whether tags fetch the right things and whether B beats A.

  python run.py                # all scenarios
  python run.py gap-down-bounce hns-forming    # specific ones
"""

from __future__ import annotations

import sys

import numpy as np

from embedder import embed
from frame import frame
from lenses import LENS_TO_CATEGORIES
from scenarios import SCENARIOS
from store import build


def _short(u, score=None, extra=""):
    cat = u.get("category", "?")
    title = (u.get("concept") or u.get("title") or "")[:52]
    s = f"    [{cat:14}] {title:52}"
    if score is not None:
        s += f" {score:.3f}"
    return s + extra


def _norm(v):
    return v / (np.linalg.norm(v) or 1.0)


def path_plain(store, sit_vec, k=6):
    return store.units_by_semantic(sit_vec, k=k)


def path_lens_tag(store, framing, sit_vec, *, pool=15, k_out=12, k_rrf=10, tilt=0.75,
                  enrich=0.5, dedup=0.95, k_tags=8):
    """v2 retrieval (query-enrichment flow). `framing` = {lens: {"phrase","weight"}}. Per lens:
      1. embed the lens phrase → pv;
      2. RESOLVE the nearest in-lens canonical tags, and DEDUP near-synonym resolutions (cosine>`dedup`)
         so the tag signal spans distinct concepts, not variants of one;
      3. ENRICH the query: enriched = normalize(pv + `enrich`·centroid(resolved tag vecs)) — the tags
         pull the query toward the corpus's real vocabulary;
      4. candidate pool = top-`pool` units by cosine(enriched, unit) over the WHOLE corpus — semantic,
         so it never bloats with vocab size (fixes the tag-membership 45%-of-corpus pool) and needs no
         category gate (works for futures/macro too).
    Fuse lenses by weighted RRF (rank-based); lens weights = the AI's importance (1-5) blended with
    uniform (`tilt`) so no framed lens is zeroed out."""
    import os
    enrich = float(os.environ.get("ENRICH", enrich))   # env-overridable for tuning sweeps
    resolved = {}
    lens_ranked: dict[str, list[int]] = {}
    lens_w = {}
    for lens, d in framing.items():
        phrase, lens_w[lens] = d["phrase"], d.get("weight", 3)
        pv = _norm(embed([phrase], input_type="query")[0])
        tags = store.resolve_tags(pv, k=k_tags, lens=lens)
        resolved[lens] = tags
        # gather resolved tag vectors, dropping near-duplicate resolutions
        kept, keptv = [], []
        for t, s in tags:
            idx = store.tag_index.get(t)
            if idx is None:
                continue
            tv = store.tag_mat[idx]
            if keptv and max(float(np.dot(kv, tv)) for kv in keptv) > dedup:
                continue
            kept.append((t, s)); keptv.append(tv)
        resolved[lens] = kept or tags
        # enrich the query with the (deduped) resolved-tag centroid
        enriched = _norm(pv + enrich * np.mean(np.array(keptv), axis=0)) if keptv else pv
        # candidate pool = top-N units by cosine(enriched, unit) over ALL units — focused, no bloat
        sims = store.unit_mat @ enriched
        lens_ranked[lens] = list(np.argsort(-sims)[:pool])

    # lens weights from the AI's importance scores, blended with uniform so no framed lens is zeroed.
    ls = list(lens_ranked)
    n = len(ls) or 1
    aw = np.array([float(lens_w[l]) for l in ls])
    aw = aw / (aw.sum() or 1.0)
    uni = np.ones(n) / n
    wv = (1.0 - tilt) * uni + tilt * aw
    wmap = {l: float(wv[i]) for i, l in enumerate(ls)}

    # centrality-weighted reciprocal-rank fusion
    rrf: dict[int, float] = {}
    contrib: dict[int, tuple[str, float]] = {}
    for l in ls:
        for rank, j in enumerate(lens_ranked[l]):
            c = wmap[l] * 1.0 / (k_rrf + rank)
            rrf[j] = rrf.get(j, 0.0) + c
            if j not in contrib or c > contrib[j][1]:
                contrib[j] = (l, c)
    top = sorted(rrf, key=lambda j: -rrf[j])[:k_out]
    out = [(store.units[j], contrib[j][0], rrf[j]) for j in top]
    return resolved, out, wmap


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    wanted = set(args)
    scen = [s for s in SCENARIOS if not wanted or s["id"] in wanted]
    log = lambda *a: print(*a, flush=True)
    # Local embeddings are unlimited → full corpus; drop pure one-off tags (freq<2) as resolution noise.
    store = build(log=log, max_per_category=None, min_tag_freq=2)

    log("\nframing scenarios via claude -p …")
    framings = {}
    for s in scen:
        framings[s["id"]] = frame(s["situation"])
        log(f"  {s['id']}: {[(l, d['weight']) for l, d in framings[s['id']].items()]}")
    warm = []
    for s in scen:
        warm.append(s["situation"])
        warm += [d["phrase"] for d in framings[s["id"]].values()]
    log(f"pre-warming {len(warm)} query embeds …")
    embed(warm, input_type="query", log=log)

    print("\n" + "=" * 100)
    for s in scen:
        print(f"\n### SCENARIO: {s['id']}\n{s['situation']}\nEXPECT: {s['expect']}\n")
        framing = framings[s["id"]]
        print("FRAMING (lenses the AI chose, with its importance weight):")
        for lens, d in sorted(framing.items(), key=lambda kv: -kv[1]["weight"]):
            print(f"  {lens:18} [{d['weight']}] → {d['phrase']}")

        sit_vec = embed([s["situation"]], input_type="query")[0]

        print("\n— PATH A: plain semantic (raw situation → units) —")
        for u, sc in path_plain(store, sit_vec, k=6):
            print(_short(u, sc))

        print("\n— PATH B: lens + tag resolution (v2: centrality-weighted RRF) —")
        resolved, out, wmap = path_lens_tag(store, framing, sit_vec)
        print("  lens centrality weights (share of final ranking):")
        for lens, w in sorted(wmap.items(), key=lambda kv: -kv[1]):
            print(f"    {lens:18} {w:5.2f}")
        print("  resolved tags per lens:")
        for lens, tags in resolved.items():
            print(f"    {lens:18} → {[t for t,_ in tags]}")
        print("  units (weighted-RRF fused):")
        for u, lens, sc in out:
            print(_short(u, sc, f"  <{lens}>"))
        print("\n" + "-" * 100)


if __name__ == "__main__":
    main()
