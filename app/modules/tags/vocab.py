"""Load the tag vocabulary and apply it to units.

Two maps from `data/tags/`:
- `tag_map_v2.json`  raw tag -> canonical tag (from the LLM taxonomy pass)
- `tag_lens_v2.json` canonical tag -> lens

The overlay never edits a unit file: `tags_raw` keeps what the dissect step wrote.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.modules.corpus.store import Unit
from app.modules.tags.lenses import LENSES


# unit category (set by the dissect step) -> the lens it belongs to
CATEGORY_LENS: dict[str, str] = {
    "psychology": "crowd-psychology", "behavioral-bias": "behavioral-bias",
    "reversal": "chart-pattern", "continuation": "chart-pattern", "candlestick": "candlestick",
    "volume": "volume", "price-action": "price-action", "trend-framework": "trend-framework",
    "indicator": "indicator", "risk": "risk", "options": "options", "general": "news-reaction",
    "india-context": "india-context", "futures": "futures", "macro-intermarket": "macro-intermarket",
}


@dataclass
class Vocabulary:
    tag_map: dict[str, str | None]
    tag_lens: dict[str, str]
    source: str

    def canonical(self, raw: list[str]) -> list[str]:
        out: list[str] = []
        for t in raw:
            c = self.tag_map.get(t)
            if c and c not in out:
                out.append(c)
        return out


def load_vocabulary(data_dir: Path) -> Vocabulary:
    d = data_dir / "tags"
    v2, lens = d / "tag_map_v2.json", d / "tag_lens_v2.json"
    if v2.exists():
        return Vocabulary(json.loads(v2.read_text()),
                          json.loads(lens.read_text()) if lens.exists() else {}, "llm-v2")
    mech = d / "tag_map.json"
    if mech.exists():
        return Vocabulary(json.loads(mech.read_text()), {}, "mechanical")
    return Vocabulary({}, {}, "raw")


def apply(vocab: Vocabulary, units: list[Unit]) -> None:
    for u in units:
        u.tags = vocab.canonical(u.tags_raw) if vocab.tag_map else list(u.tags_raw)


def tag_index(vocab: Vocabulary, units: list[Unit], min_freq: int) -> tuple[list[str], list[str]]:
    """Distinct canonical tags used by at least `min_freq` units, and each tag's lens.

    The lens comes from the taxonomy when it has one; otherwise from the dominant unit category
    (`CATEGORY_LENS`), with 'news-reaction' as the catch-all.
    """
    cats: dict[str, Counter] = {}
    for u in units:
        for t in u.tags:
            cats.setdefault(t, Counter())[u.category] += 1
    tags = sorted(t for t, c in cats.items() if sum(c.values()) >= min_freq)
    lenses = []
    for t in tags:
        lens = vocab.tag_lens.get(t)
        if lens not in LENSES:
            dominant = cats[t].most_common(1)[0][0]
            lens = CATEGORY_LENS.get(dominant, "news-reaction")
        lenses.append(lens)
    return tags, lenses
