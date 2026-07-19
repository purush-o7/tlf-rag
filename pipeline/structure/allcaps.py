"""All-caps title detection — for essay/title-structured books (e.g. Mackay) that lack "Chapter N".

Collects ALL-CAPS lines as candidate section titles, suppresses **running heads** (a title repeated
on every page shows up many times), keeps the first occurrence of each, then merges short leading
spans forward so front-matter ("PREFACE", "CONTENTS") doesn't fragment the first real section.
Runs only as a fallback, after chapter/part heading detection.
"""

from __future__ import annotations

import re
from collections import Counter

from ..models import ChapterSpan, LoadedDoc

_CAPS_LINE = re.compile(r"^[ \t]*([A-Z][A-Z0-9 '’.&,\-]{4,46})[ \t]*$", re.M)
_MIN = 1500


class AllCapsDetector:
    name = "allcaps"

    def detect(self, doc: LoadedDoc, clean_text: str) -> list[ChapterSpan] | None:
        cands = [(m.start(), m.group(1).strip()) for m in _CAPS_LINE.finditer(clean_text)]
        if len(cands) < 4:
            return None

        counts = Counter(t for _, t in cands)
        cands = [(p, t) for (p, t) in cands if counts[t] <= 3]   # drop running heads

        seen: set[str] = set()
        uniq: list[tuple[int, str]] = []
        for p, t in cands:
            if t not in seen:
                seen.add(t)
                uniq.append((p, t))
        if len(uniq) < 4:
            return None

        # contiguous spans between successive titles
        spans = []
        for i, (p, t) in enumerate(uniq):
            end = uniq[i + 1][0] if i + 1 < len(uniq) else len(clean_text)
            spans.append([p, end, t])

        # merge any span shorter than _MIN into the previous (front-matter / sub-headers)
        merged: list[list] = []
        for s in spans:
            if merged and (s[1] - merged[-1][0]) and (s[0] - merged[-1][0]) < _MIN:
                merged[-1][1] = s[1]
            else:
                merged.append(s)
        merged = [m for m in merged if (m[1] - m[0]) >= _MIN]
        if len(merged) < 3:
            return None
        return [ChapterSpan(i, t.title(), p, e, self.name) for i, (p, e, t) in enumerate(merged)]
