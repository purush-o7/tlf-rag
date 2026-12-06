"""Mechanical tag normalisation: raw tags -> a deduplicated canonical vocabulary, three passes.

1. LEXICAL  lowercase, unify separators, strip punctuation, merge plurals whose singular exists.
2. STOP     drop generic non-concept tags (direction, timeframe, filler) and dissection noise.
3. EMBED    frequent tags become seeds; a rare tag folds into its nearest seed above `attach_sim`,
            else is dropped; near-duplicate seeds merge into the more frequent one. A tag whose
            tokens are a subset of another's (reversal vs climax-reversal) never merges into it:
            the compound carries real signal.

Pure: the caller passes the units' (tags, category) and an embedding function.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Callable, Iterable

import numpy as np

CORE_FREQ = 3
ATTACH_SIM = 0.90
MERGE_SIM = 0.95

STOP = {
    "neutral", "bullish", "bearish", "bull", "bear", "long", "short", "up", "down", "sideways",
    "daily", "intraday", "weekly", "monthly", "hourly", "yearly", "short-term", "long-term",
    "medium-term", "general", "misc", "miscellaneous", "other", "n-a", "na", "none", "trading",
    "stock", "stocks", "market", "markets", "price", "chart", "pattern", "patterns", "signal",
    "signals", "indicator", "trade", "trades",
}

_NOISE_RE = re.compile(
    r"^(bearish|bullish)-(for|on|against|to|when|if|despite|during|after|before|as|by|with|in)-"
    r"|^\d"
    r"|\b(17th|18th|19th|20th|21st)-century\b"
    r"|^(19|20)\d\d")


def lex(t: str) -> str:
    t = t.strip().lower()
    t = t.replace("_", "-").replace(" ", "-").replace("/", "-").replace("&", "and")
    t = re.sub(r"[^a-z0-9-]", "", t)
    return re.sub(r"-{2,}", "-", t).strip("-")


def is_noise(t: str) -> bool:
    return len(t) <= 2 or bool(_NOISE_RE.search(t)) or bool(re.fullmatch(r"[\d.%kmd+-]+", t))


def _generalizes(a: str, b: str) -> bool:
    ta, tb = frozenset(a.split("-")), frozenset(b.split("-"))
    return ta <= tb or tb <= ta


def normalize(units: Iterable[tuple[list[str], str]],
              embed: Callable[[list[str]], np.ndarray]) -> tuple[dict[str, str | None], dict[str, dict]]:
    """Returns (raw -> canonical or None, canonical -> {freq, categories, variants})."""
    units = list(units)
    seen = Counter(lex(t) for tags, _ in units for t in tags if lex(t))
    vocab_forms = set(seen)

    def singular(L: str) -> str:
        if L.endswith("ies") and L[:-3] + "y" in vocab_forms:
            return L[:-3] + "y"
        if L.endswith("es") and L[:-2] in vocab_forms:
            return L[:-2]
        if L.endswith("s") and not L.endswith("ss") and L[:-1] in vocab_forms:
            return L[:-1]
        return L

    raw_to_lex: dict[str, str] = {}
    freq: Counter = Counter()
    cats: dict[str, Counter] = defaultdict(Counter)
    for tags, cat in units:
        for t in tags:
            L = lex(t)
            L = singular(L) if L else ""
            raw_to_lex[t] = L
            if L:
                freq[L] += 1
                cats[L][cat] += 1

    dropped = {L for L in freq if L in STOP or is_noise(L)}
    live = sorted((L for L in freq if L not in dropped), key=lambda L: (-freq[L], L))
    vecs = np.asarray(embed(live), dtype=np.float32) if live else np.zeros((0, 1), np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vn = vecs / norms

    seeds: list[str] = []
    seed_vecs: list[np.ndarray] = []
    to_canon: dict[str, str] = {}

    def nearest(L: str, v: np.ndarray, thresh: float) -> str | None:
        if not seeds:
            return None
        sims = np.asarray(seed_vecs) @ v
        for j in np.argsort(-sims):
            if sims[j] < thresh:
                return None
            if not _generalizes(L, seeds[j]):
                return seeds[j]
        return None

    for i, L in enumerate(live):
        v = vn[i]
        if freq[L] >= CORE_FREQ:
            dup = nearest(L, v, MERGE_SIM)
            if dup:
                to_canon[L] = dup
            else:
                seeds.append(L)
                seed_vecs.append(v)
                to_canon[L] = L
        else:
            to_canon[L] = nearest(L, v, ATTACH_SIM) or ""

    raw_to_canon: dict[str, str | None] = {}
    for raw, L in raw_to_lex.items():
        c = "" if (not L or L in dropped) else to_canon.get(L, "")
        raw_to_canon[raw] = c or None

    variants: dict[str, set] = defaultdict(set)
    for raw, c in raw_to_canon.items():
        if c:
            variants[c].add(raw)
    vocab: dict[str, dict] = {}
    for c in seeds:
        cc: Counter = Counter()
        f = 0
        for L, target in to_canon.items():
            if target == c:
                f += freq[L]
                cc.update(cats[L])
        vocab[c] = {"freq": f, "categories": dict(cc), "variants": sorted(variants.get(c, []))}
    return raw_to_canon, vocab
