"""Shared helper: turn a known list of chapter titles into char-offset spans.

Used by both the PDF-outline and EPUB-nav detectors — they differ only in where the titles come
from. We locate each title in the clean text (order-preserving forward search) and cut spans between
successive hits. Titles that can't be found are skipped rather than guessed.
"""

from __future__ import annotations

import re

from ..models import ChapterSpan

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def spans_from_titles(clean_text: str, titles: list[str], detector: str,
                      *, min_titles: int = 3, start_offset: int = 0) -> list[ChapterSpan] | None:
    # Search the raw (lowercased) text with a whitespace-flexible pattern. ``start_offset`` lets a
    # TOC-based caller skip past the printed contents list so titles match in the body, not the TOC.
    raw_low = clean_text.lower()
    found: list[tuple[int, str]] = []
    cursor = start_offset
    for t in titles:
        key = _norm(t)
        if len(key) < 4:
            continue
        # whitespace-flexible search so "the crowd" matches "the\ncrowd"
        pat = re.compile(re.escape(key).replace(r"\ ", r"\s+"))
        m = pat.search(raw_low, cursor)
        if not m:
            m = pat.search(raw_low, start_offset)   # fall back (out-of-order), still past the TOC
        if m:
            found.append((m.start(), t.strip()))
            cursor = m.end()
    # de-dup by position, keep order
    found = sorted({p: t for p, t in found}.items())
    if len(found) < min_titles:
        return None
    spans = []
    for i, (pos, title) in enumerate(found):
        end = found[i + 1][0] if i + 1 < len(found) else len(clean_text)
        spans.append(ChapterSpan(i, title[:120], pos, end, detector))
    return spans
