"""Phase 2.5 — tag normalisation. Turns 8,171 noisy raw tags into a clean canonical vocabulary
via three ordered passes, and emits a pure raw->canonical OVERLAY (mutates no corpus files):

  1. LEXICAL   — lowercase, unify space/underscore->hyphen, strip punctuation, merge simple plurals.
  2. STOPLIST  — drop generic non-concept tags (sentiment / timeframe / direction / filler); these
                 are metadata, not retrieval concepts, and they swamp the top of the frequency list.
  3. EMBED     — embed surviving distinct tags; frequent ones become canonical SEEDS; every other tag
                 attaches to its nearest seed above a cosine threshold, else is dropped as a one-off.
                 Near-duplicate seeds are merged into the higher-frequency member.

Outputs (written to testbed/):
  tag_map.json    {raw_tag -> canonical | null(dropped)}
  tag_vocab.json  {canonical -> {freq, categories:{cat:count}, variants:[...]}}
  tagnorm_report.txt   human-readable sample of merges/drops for eyeballing.

Run:  python tagnorm.py            # build with defaults
      python tagnorm.py --report   # also print the report to stdout
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from embedder import embed
from store import load_units

HERE = Path(__file__).resolve().parent

# --- tunables ---
CORE_FREQ = 3      # a lexical tag at/above this freq is eligible to be a canonical seed
ATTACH_SIM = 0.90  # a rarer tag folds into its nearest seed if cosine >= this, else dropped
MERGE_SIM = 0.95   # two seeds this similar collapse into the higher-frequency one

# Auto-generated dissection noise that is never a real concept — force-dropped regardless of freq.
_NOISE_RE = re.compile(
    r"^(bearish|bullish)-(for|on|against|to|when|if|despite|during|after|before|as|by|with|in)-"
    r"|^\d"                    # starts with a digit (years, 10ma, 120min, 150-day)
    r"|\b(17th|18th|19th|20th|21st)-century\b"
    r"|^(19|20)\d\d")          # bare years


def is_noise(L: str) -> bool:
    if len(L) <= 2:
        return True
    if _NOISE_RE.search(L):
        return True
    if re.fullmatch(r"[\d.%kmd+-]+", L):   # %k, +di, 10-point-brick residue
        return True
    return False


def _toks(L: str) -> frozenset:
    return frozenset(L.split("-"))


def _generalizes(a: str, b: str) -> bool:
    """True if one tag's tokens are a subset of the other's — i.e. one is a specialization of the
    other (climax-reversal vs reversal). Such pairs must NOT merge; the compound carries real signal."""
    ta, tb = _toks(a), _toks(b)
    return ta <= tb or tb <= ta

# Generic, non-concept tags — sentiment / direction / timeframe / filler. Dropped (belong in metadata).
STOP = {
    "neutral", "bullish", "bearish", "bull", "bear", "long", "short", "up", "down", "sideways",
    "daily", "intraday", "weekly", "monthly", "hourly", "yearly", "short-term", "long-term",
    "medium-term", "general", "misc", "miscellaneous", "other", "n-a", "na", "none", "trading",
    "stock", "stocks", "market", "markets", "price", "chart", "pattern", "patterns", "signal",
    "signals", "indicator", "trade", "trades",
}


def lex(t: str) -> str:
    """Lexical canonical form of a raw tag string."""
    t = t.strip().lower()
    t = t.replace("_", "-").replace(" ", "-").replace("/", "-").replace("&", "and")
    t = re.sub(r"[^a-z0-9-]", "", t)
    t = re.sub(r"-{2,}", "-", t).strip("-")
    return t


def build(*, report=False):
    units = load_units()

    # ---- pass 1: lexical. raw -> lex, with plural merge against the lex vocabulary ----
    raw_to_lex: dict[str, str] = {}
    lex_freq: Counter = Counter()
    lex_cats: dict[str, Counter] = defaultdict(Counter)
    # first materialise every lex form + freq so plural merge can see siblings
    tmp_freq: Counter = Counter()
    for u in units:
        for t in (u.get("tags") or []):
            L = lex(t)
            if L:
                tmp_freq[L] += 1
    lex_vocab = set(tmp_freq)

    def plural_merge(L: str) -> str:
        # oscillators -> oscillator ; strategies -> strategy ; only when the singular exists
        if L.endswith("ies") and (L[:-3] + "y") in lex_vocab:
            return L[:-3] + "y"
        if L.endswith("es") and L[:-2] in lex_vocab:
            return L[:-2]
        if L.endswith("s") and not L.endswith("ss") and L[:-1] in lex_vocab:
            return L[:-1]
        return L

    for u in units:
        cat = u.get("category")
        for t in (u.get("tags") or []):
            L = lex(t)
            if not L:
                raw_to_lex[t] = ""  # empties -> dropped
                continue
            L = plural_merge(L)
            raw_to_lex[t] = L
            lex_freq[L] += 1
            lex_cats[L][cat] += 1

    # ---- pass 2: stoplist + noise ----
    dropped_stop = {L for L in lex_freq if L in STOP or is_noise(L)}
    live = [L for L in lex_freq if L not in dropped_stop]

    # ---- pass 3: embed + seed/attach/merge (token-subset guard prevents specialization collapse) ----
    live_sorted = sorted(live, key=lambda L: -lex_freq[L])          # frequent first
    vecs = embed(live_sorted, input_type="document",
                 log=lambda *a: print(*a, flush=True))
    n = np.linalg.norm(vecs, axis=1, keepdims=True); n[n == 0] = 1.0
    vn = vecs / n
    idx = {L: i for i, L in enumerate(live_sorted)}

    seeds: list[str] = []          # canonical tags, in freq order
    seed_vecs: list[np.ndarray] = []
    lex_to_canon: dict[str, str] = {}

    def best_seed(L, v, thresh):
        """Nearest seed with cosine >= thresh that is NOT a generalization/specialization of L."""
        if not seeds:
            return None
        sims = np.asarray(seed_vecs) @ v
        for j in np.argsort(-sims):
            if sims[j] < thresh:
                return None
            if not _generalizes(L, seeds[j]):
                return seeds[j]
        return None

    for L in live_sorted:
        v = vn[idx[L]]
        if lex_freq[L] >= CORE_FREQ:
            # frequent enough to stand alone — unless it's a near-dup synonym of an existing seed
            dup = best_seed(L, v, MERGE_SIM)
            if dup:
                lex_to_canon[L] = dup
            else:
                seeds.append(L); seed_vecs.append(v); lex_to_canon[L] = L
        else:
            # rare — fold into nearest synonym seed if close enough, else drop
            s = best_seed(L, v, ATTACH_SIM)
            lex_to_canon[L] = s or ""

    # ---- compose raw -> canonical, and vocab stats ----
    raw_to_canon: dict[str, str | None] = {}
    for raw, L in raw_to_lex.items():
        canon = "" if (not L or L in dropped_stop) else lex_to_canon.get(L, "")
        raw_to_canon[raw] = canon or None

    vocab: dict[str, dict] = {}
    variants: dict[str, set] = defaultdict(set)
    for raw, canon in raw_to_canon.items():
        if canon:
            variants[canon].add(raw)
    for canon in seeds:
        cats = Counter()
        freq = 0
        for L, c in lex_to_canon.items():
            if c == canon:
                freq += lex_freq[L]
                cats.update(lex_cats[L])
        vocab[canon] = {"freq": freq, "categories": dict(cats),
                        "variants": sorted(variants.get(canon, []))}

    (HERE / "tag_map.json").write_text(json.dumps(raw_to_canon, indent=0, sort_keys=True))
    (HERE / "tag_vocab.json").write_text(json.dumps(vocab, indent=0, sort_keys=True))

    # ---- report ----
    kept = sum(1 for v in raw_to_canon.values() if v)
    lines = []
    lines.append(f"raw distinct tags : {len(raw_to_canon)}")
    lines.append(f"  after lexical    : {len(lex_freq)}")
    lines.append(f"  stoplisted       : {len(dropped_stop)}")
    lines.append(f"canonical vocab    : {len(vocab)}")
    lines.append(f"raw tags kept/mapped: {kept}  dropped: {len(raw_to_canon)-kept}")
    occ_before = sum(len(u.get('tags') or []) for u in units)
    occ_after = sum(1 for u in units for t in (u.get('tags') or []) if raw_to_canon.get(t))
    lines.append(f"tag OCCURRENCES    : {occ_before} -> {occ_after} "
                 f"({occ_after/len(units):.1f}/unit)")
    lines.append("\n--- 30 largest canonical clusters (merges) ---")
    for canon, d in sorted(vocab.items(), key=lambda kv: -len(kv[1]["variants"]))[:30]:
        vs = [v for v in d["variants"] if lex(v) != canon][:8]
        lines.append(f"  {canon:28} freq={d['freq']:5}  <= {vs}")
    lines.append("\n--- 25 sample DROPPED tags (one-offs / no home) ---")
    drops = [r for r, c in sorted(raw_to_canon.items()) if not c and r not in STOP and lex(r) not in dropped_stop]
    lines.append("  " + ", ".join(drops[:25]))
    lines.append("\n--- stoplisted ---")
    lines.append("  " + ", ".join(sorted(dropped_stop)))
    report_txt = "\n".join(lines)
    (HERE / "tagnorm_report.txt").write_text(report_txt)
    if report:
        print("\n" + report_txt)
    else:
        print("\n".join(lines[:8]))
    print(f"\nwrote tag_map.json ({len(raw_to_canon)}), tag_vocab.json ({len(vocab)}), tagnorm_report.txt")
    return raw_to_canon, vocab


if __name__ == "__main__":
    build(report="--report" in sys.argv)
