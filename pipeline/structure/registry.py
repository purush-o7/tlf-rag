"""Try detectors best-first; fall back to whole-book so structure detection never fails.

Order: PDF outline (bookmarks) → EPUB nav → heading heuristic → whole-book single span.

COVERAGE GUARD: a detector is accepted only if its spans cover ≥ ``_MIN_COVERAGE`` of the clean text.
Without this, a detector that finds only *part* of the book (e.g. a PDF outline with bookmarks solely
for the appendices/glossary) is accepted and the entire main body is silently dropped — which happened
to Grimes (14% captured). Rejecting low-coverage results falls through to the next detector and, if none
qualifies, to a whole-text span (100% coverage; the dissector then passages it), so no content is lost.
"""

from __future__ import annotations

from ..models import ChapterSpan, LoadedDoc
from .allcaps import AllCapsDetector
from .epub import EpubDetector
from .headings import HeadingDetector
from .outline import OutlineDetector
from .toc import TocDetector

_DETECTORS = [OutlineDetector(), EpubDetector(), HeadingDetector(), TocDetector(), AllCapsDetector()]
_MIN_COVERAGE = 0.55   # spans must cover ≥55% of the text, else the detector likely missed the body


def _coverage(spans: list[ChapterSpan], n: int) -> float:
    return sum(max(0, s.end - s.start) for s in spans) / n if n else 0.0


def detect_structure(doc: LoadedDoc, clean_text: str) -> list[ChapterSpan]:
    n = len(clean_text)
    for detector in _DETECTORS:
        try:
            spans = detector.detect(doc, clean_text)
        except Exception:  # noqa: BLE001 — a broken detector shouldn't sink the book
            spans = None
        if spans and len(spans) >= 2 and _coverage(spans, n) >= _MIN_COVERAGE:
            return spans
    return [ChapterSpan(0, "Full text", 0, len(clean_text), "whole")]
