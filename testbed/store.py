"""Load the 8,282 concept-units, embed them + the tag vocabulary, build the in-memory indices.

Two indices:
- UNIT index  — each unit's (synopsis + content) embedded → the passage/evidence layer.
- TAG index   — each distinct tag embedded (with its lens) → the resolution surface the AI queries.

This is the isolated "separate database" (numpy, on disk via the embedder cache).
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from embedder import DIM, cosine_topk, embed, normalize

BOOKS = Path(__file__).resolve().parent.parent
UNITS_GLOB = str(BOOKS / "processed" / "*" / "units" / "*.json")
# Phase 2.5 overlay: apply a raw->canonical tag map at load time (mutates no corpus file). Keeps the
# original list as tags_raw so un-normalised behaviour stays reproducible. Prefers the Opus taxonomy
# (v2: raw->canonical + a deliberate lens per concept); falls back to the mechanical map.
_V2_MAP_F = Path(__file__).with_name("tag_map_v2.json")
_V2_LENS_F = Path(__file__).with_name("tag_lens_v2.json")
_MECH_MAP_F = Path(__file__).with_name("tag_map.json")

if _V2_MAP_F.exists():
    _TAG_MAP = json.loads(_V2_MAP_F.read_text())
    _TAG_LENS = json.loads(_V2_LENS_F.read_text()) if _V2_LENS_F.exists() else {}
    _VOCAB = "opus-v2"
elif _MECH_MAP_F.exists():
    _TAG_MAP = json.loads(_MECH_MAP_F.read_text())
    _TAG_LENS = {}
    _VOCAB = "mechanical"
else:
    _TAG_MAP, _TAG_LENS, _VOCAB = None, {}, "raw"


def _norm_tags(raw: list[str]) -> list[str]:
    if _TAG_MAP is None:
        return list(raw or [])
    out = []
    for t in (raw or []):
        c = _TAG_MAP.get(t)
        if c and c not in out:
            out.append(c)
    return out


def load_units() -> list[dict]:
    units = []
    for f in sorted(glob.glob(UNITS_GLOB)):
        slug = Path(f).parts[-3]
        rec = json.load(open(f))
        for u in rec.get("units", []):
            if not (u.get("content") or "").strip():
                continue
            u = dict(u)
            u["_book"] = slug
            u["tags_raw"] = list(u.get("tags") or [])
            u["tags"] = _norm_tags(u.get("tags"))
            units.append(u)
    return units


class Store:
    def __init__(self, units, unit_mat, tags, tag_lens, tag_mat):
        self.units = units
        self.unit_mat = normalize(unit_mat)            # (n_units, DIM)
        self.tags = tags                                # list[str] distinct tag strings
        self.tag_lens = tag_lens                        # parallel list of the tag's lens
        self.tag_mat = normalize(tag_mat)               # (n_tags, DIM)
        # per-unit lowercased tag set + per-lens canonical-tag set (kept for diagnostics)
        self.unit_tagsets = [{t.lower() for t in (u.get("tags") or [])} for u in units]
        self._lens_tags: dict[str, set] = {}
        # name -> row index into tag_mat, so retrieval can fetch a resolved tag's embedding to ENRICH
        # the lens query (query expansion) instead of relying on exact-string tag overlap.
        self.tag_index = {t: i for i, t in enumerate(tags)}

    def lens_tags(self, lens: str) -> set:
        if lens not in self._lens_tags:
            self._lens_tags[lens] = {self.tags[i].lower() for i, L in enumerate(self.tag_lens) if L == lens}
        return self._lens_tags[lens]

    # ---- retrieval primitives ----
    def units_by_semantic(self, qvec, k=8):
        return [(self.units[i], s) for i, s in cosine_topk(qvec, self.unit_mat, k)]

    def resolve_tags(self, qvec, k=6, lens=None):
        """Nearest canonical tags to a query vector, optionally restricted to a lens subspace."""
        if lens:
            mask = [i for i, L in enumerate(self.tag_lens) if L == lens]
            if not mask:
                return []
            sub = self.tag_mat[mask]
            q = qvec / (np.linalg.norm(qvec) or 1.0)
            sims = sub @ q
            order = np.argsort(-sims)[:k]
            return [(self.tags[mask[o]], float(sims[o])) for o in order]
        return [(self.tags[i], s) for i, s in cosine_topk(qvec, self.tag_mat, k)]

    def units_with_tags(self, want_tags: set[str]):
        want = {t.lower() for t in want_tags}
        return [u for u in self.units if want & {t.lower() for t in (u.get("tags") or [])}]


def build(log=print, *, max_per_category=None, min_tag_freq=1) -> Store:
    """max_per_category / min_tag_freq subset the corpus to keep embed volume small (free-tier RPM)."""
    log("loading units…")
    units = load_units()
    if max_per_category:
        by_cat: dict[str, list] = {}
        for u in units:
            by_cat.setdefault(u.get("category"), []).append(u)
        units = [u for cat, lst in by_cat.items() for u in lst[:max_per_category]]
    log(f"  {len(units)} units (subset={bool(max_per_category)})")

    # tag vocabulary FIRST (so we can drop one-offs before embedding)
    tag_lens_counter: dict[str, Counter] = {}
    for u in units:
        cat = u.get("category")
        for t in (u.get("tags") or []):
            tag_lens_counter.setdefault(t, Counter())[cat] += 1
    tags = sorted(t for t, c in tag_lens_counter.items() if sum(c.values()) >= min_tag_freq)
    # lens per tag: prefer the Opus taxonomy's deliberate lens; fall back to dominant unit-category.
    tag_lens = [_TAG_LENS.get(t) or tag_lens_counter[t].most_common(1)[0][0] for t in tags]
    log(f"vocab source: {_VOCAB}  ({sum(1 for t in tags if t in _TAG_LENS)}/{len(tags)} tags have a taxonomy lens)")

    log(f"embedding {len(units)} units + {len(tags)} tags (~{(len(units)+len(tags))//128+1} requests, "
        f"3 RPM → ~{((len(units)+len(tags))//128+1)*21//60}m)…")
    # embed synopsis + full content. 16k chars (~4k tokens) covers every real atomic unit (max ~2,870
    # tokens) with no truncation, while staying far under voyage-4-large's 32k-token cap. It's a guard
    # for pathological units (e.g. index/reference lists), not a quality limit.
    unit_texts = [((u.get("synopsis") or "") + "\n" + (u.get("content") or ""))[:16000] for u in units]
    unit_mat = embed(unit_texts, input_type="document", log=log)
    tag_mat = embed(tags, input_type="document", log=log)

    return Store(units, unit_mat, tags, tag_lens, tag_mat)
