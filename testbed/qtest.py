"""Query-model & dimension STRESS TEST — cross-searching against the voyage-4-large document index
(shared Voyage-4 embedding space). How much does swapping the QUERY model (large→base→lite) or
truncating dims (1024→512→256) degrade retrieval? Includes the extreme corner (lite @ 256).

No claude — safe to run alongside dissection. Doc index = OLD corpus only (stable, fully cached with
voyage-4-large), so results aren't polluted by the in-progress new-book dissection.

Metrics per config, vs the GOLD baseline (large query @ 1024, matched):
  overlap@10  — Jaccard of top-10 unit sets vs gold (1.0 = identical retrieval)
  rankcorr    — how similar the ordering is (Spearman on shared items)
  expect@10   — fraction of each scenario's expected concepts present in top-10 (absolute quality)
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np

import embedder  # noqa: F401 — importing loads testbed/.env keys + cache dir
from scenarios import SCENARIOS
from store import load_units, normalize

CACHE = Path(__file__).with_name("cache")
KEY = os.environ.get("VOYAGE_API_KEY", "")
NEW = ("schwager", "mcmillan", "passarelli", "sinclair", "lien",
       "trivedi", "kumar", "kleinman", "soros", "shiller")
K = 10  # top-k for overlap


def vembed(texts, model, dim, input_type):
    """Query-embed with an explicit Voyage model + output_dimension, on-disk cached."""
    def ckey(t):
        return hashlib.sha256(f"{model}\x00{dim}\x00{input_type}\x00{t}".encode()).hexdigest()
    out = [None] * len(texts); todo = []
    for i, t in enumerate(texts):
        f = CACHE / f"{ckey(t)}.npy"
        if f.exists(): out[i] = np.load(f)
        else: todo.append(i)
    for s in range(0, len(todo), 128):
        idx = todo[s:s + 128]
        r = httpx.post("https://api.voyageai.com/v1/embeddings", timeout=60,
                       headers={"Authorization": f"Bearer {KEY}"},
                       json={"input": [texts[i][:8000] for i in idx], "model": model,
                             "input_type": input_type, "output_dimension": dim})
        r.raise_for_status()
        for j, row in zip(idx, sorted(r.json()["data"], key=lambda d: d.get("index", 0))):
            a = np.asarray(row["embedding"], dtype=np.float32)
            np.save(CACHE / f"{ckey(texts[j])}.npy", a); out[j] = a
    return np.vstack(out)


def topk(qv_raw, umat_raw, k, dim):
    q = qv_raw[:dim]; q = q / (np.linalg.norm(q) or 1.0)
    m = normalize(umat_raw[:, :dim])
    sims = m @ q
    idx = np.argsort(-sims)[:k]
    return list(idx), sims[idx]


def overlap(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa or sb) else 1.0


def rankcorr(a, b):
    shared = [x for x in a if x in b]
    if len(shared) < 2: return float("nan")
    ra = {x: i for i, x in enumerate(a)}; rb = {x: i for i, x in enumerate(b)}
    xa = np.array([ra[x] for x in shared]); xb = np.array([rb[x] for x in shared])
    if xa.std() == 0 or xb.std() == 0: return float("nan")
    return float(np.corrcoef(xa, xb)[0, 1])


def expect_terms(s):
    parts = re.split(r"[;/]", s.lower())
    return [p.strip() for p in parts if len(p.strip()) >= 4][:8]


def expect_hit(units, idxs, terms):
    blob = " ".join((units[i].get("concept") or "") + " " + (units[i].get("synopsis") or "") + " "
                     + " ".join(units[i].get("tags") or []) for i in idxs).lower()
    if not terms: return float("nan")
    return sum(1 for t in terms if any(w in blob for w in t.split() if len(w) > 3)) / len(terms)


def main():
    log = lambda *a: print(*a, flush=True)
    units = [u for u in load_units() if u["_book"] not in NEW]
    log(f"doc index (OLD corpus): {len(units)} units, voyage-4-large 1024 (cached)")
    texts = [((u.get("synopsis") or "") + "\n" + (u.get("content") or ""))[:6000] for u in units]
    umat = embedder.embed(texts, input_type="document", log=lambda *a: None)  # large docs, cached

    sits = [s["situation"] for s in SCENARIOS]
    terms = [expect_terms(s["expect"]) for s in SCENARIOS]

    # query embeds per model (raw 1024), timed
    qcache = {}
    for model in ["voyage-4-large", "voyage-4", "voyage-4-lite"]:
        t = time.time()
        qcache[model] = vembed(sits, model, 1024, "query")
        log(f"  embedded {len(sits)} queries with {model:16} in {time.time()-t:5.1f}s")

    # configs: (label, query_model, dim)
    configs = [
        ("large @1024 (GOLD)", "voyage-4-large", 1024),
        ("voyage-4 @1024",     "voyage-4",       1024),
        ("lite @1024",         "voyage-4-lite",  1024),
        ("large @512",         "voyage-4-large", 512),
        ("large @256",         "voyage-4-large", 256),
        ("lite @512",          "voyage-4-lite",  512),
        ("lite @256",          "voyage-4-lite",  256),
    ]

    # gold top-k per scenario
    gold = [topk(qcache["voyage-4-large"][i], umat, K, 1024)[0] for i in range(len(sits))]

    print("\n" + "=" * 82)
    print(f"{'config':22} {'overlap@10':>11} {'rankcorr':>9} {'expect@10':>10}   (vs GOLD)")
    print("-" * 82)
    rows = []
    for label, model, dim in configs:
        ov = []; rc = []; ex = []
        for i in range(len(sits)):
            idxs = topk(qcache[model][i], umat, K, dim)[0]
            ov.append(overlap(idxs, gold[i]))
            rc.append(rankcorr(idxs, gold[i]))
            ex.append(expect_hit(units, idxs, terms[i]))
        movr = np.nanmean(ov); mrc = np.nanmean(rc); mex = np.nanmean(ex)
        rows.append((label, movr, mrc, mex))
        print(f"{label:22} {movr:11.2f} {mrc:9.2f} {mex:10.2f}")
    print("=" * 82)
    gold_ex = rows[0][3]
    print(f"\nGOLD expect@10 = {gold_ex:.2f}. 'overlap@10'=1.00 means identical retrieval to GOLD.")
    print("Read: if lite@1024 overlap is high AND expect@10 ≈ gold, the small query model 'fits'.")


if __name__ == "__main__":
    main()
