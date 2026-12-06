"""Detect chapters from a printed 'Contents' list — for older books with roman/numeric chapters.

Parses the entries under a CONTENTS heading ("I. The Speculative Cycle 9") to get real chapter
*titles*, then locates those titles in the body (searching past the TOC so it doesn't match the list
itself). Gives clean titles where the heading heuristic sees only bare numerals.
"""

from __future__ import annotations

import re

from ..models import ChapterSpan, LoadedDoc
from ._titlematch import spans_from_titles

_CONTENTS = re.compile(r"^[ \t]*(?:table of\s+)?contents\b", re.I | re.M)
# "IV. Confusing the Present … 55"  /  "3) The Anchor …… 40"
_ENTRY_PAGED = re.compile(
    r"^[ \t]*(?:[IVXLCDM]{1,6}|\d{1,3})[.)]\s+(.+?)[ \t.]*\d{1,4}[ \t]*$", re.M)
# "IV. Confusing the Present with the Future"  (no page number)
_ENTRY_PLAIN = re.compile(
    r"^[ \t]*(?:[IVXLCDM]{1,6}|\d{1,3})[.)]\s+([A-Z].{3,70})$", re.M)

_REGION = 8000   # a contents list sits within a few KB of its heading


class TocDetector:
    name = "toc"

    def detect(self, doc: LoadedDoc, clean_text: str) -> list[ChapterSpan] | None:
        m = _CONTENTS.search(clean_text)
        if not m:
            return None
        region = clean_text[m.end():m.end() + _REGION]

        entries = list(_ENTRY_PAGED.finditer(region))
        if len(entries) < 3:
            entries = list(_ENTRY_PLAIN.finditer(region))
        titles = [e.group(1).strip(" .—-") for e in entries]
        titles = [re.sub(r"\s+", " ", t) for t in titles if len(t.strip()) >= 4][:80]
        if len(titles) < 3:
            return None

        # start body search just past the last parsed TOC entry
        start = m.end() + (entries[-1].end() if entries else 0)
        return spans_from_titles(clean_text, titles, self.name, start_offset=start)
