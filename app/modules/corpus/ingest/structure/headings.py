"""Heuristic chapter detection from heading lines — the universal fallback.

Matches "CHAPTER IV", "Chapter 12", "PART II", or numbered headings, then cuts spans between them.
Two guards keep it honest:
- a heading LINE must be short (``MAX_HEADING_LINE``) — this rejects prose like "In this chapter I
  have made two claims…" where "chapter I" would otherwise read as a roman numeral;
- spans shorter than ``MIN_CHAPTER_CHARS`` are dropped, so a printed Table of Contents (a cluster of
  short-gap headings near the front) collapses and only real chapters survive.
"""

from __future__ import annotations

import re

from ..models import ChapterSpan, LoadedDoc

# The numeral must be followed by end-of-line, punctuation, or whitespace+Uppercase — NOT a lowercase
# word. This rejects prose like "Part 2 updates the study…" and "chapter I have made two claims…"
# while keeping real headings ("Part V. Two Selves", "CHAPTER 3 The Anchor", "Chapter 5").
# (?-i:…) keeps the title-start check case-SENSITIVE even though the rest is case-insensitive —
# otherwise re.I would let [A-Z] match a lowercase word and the prose guard would do nothing.
_HEADING = re.compile(
    r"^[ \t]*(?:chapter|part|section)\s+(?:[ivxlcdm]{1,7}|\d{1,3})"
    r"(?=[ \t]*(?:$|[.:)\-—]|\s+(?-i:[A-Z“\"'])))"
    r"[^\n]*",
    re.I | re.M,
)
_NUMBERED = re.compile(r"^[ \t]{0,3}(\d{1,2})[.)]\s+([A-Z][^\n]{2,60})$", re.M)

MIN_CHAPTER_CHARS = 1200    # shorter ⇒ TOC line / stray heading, not a chapter
MAX_HEADING_LINE = 70       # a heading is a short line, not a sentence


class HeadingDetector:
    name = "headings"

    def detect(self, doc: LoadedDoc, clean_text: str) -> list[ChapterSpan] | None:
        matches = [m for m in _HEADING.finditer(clean_text)
                   if len(m.group(0).strip()) <= MAX_HEADING_LINE]
        if len(matches) < 3:
            matches = [m for m in _NUMBERED.finditer(clean_text)
                       if len(m.group(0).strip()) <= MAX_HEADING_LINE]
        if len(matches) < 3:
            return None

        raw = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(clean_text)
            title = " ".join(m.group(0).split())[:120]
            raw.append((start, end, title))

        kept = [(s, e, t) for (s, e, t) in raw if (e - s) >= MIN_CHAPTER_CHARS]
        if len(kept) < 2:
            return None
        return [ChapterSpan(i, t, s, e, self.name) for i, (s, e, t) in enumerate(kept)]
