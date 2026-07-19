"""Detect chapters from EPUB nav titles (captured by the loader into meta['toc_titles'])."""

from __future__ import annotations

from ..models import ChapterSpan, LoadedDoc
from ._titlematch import spans_from_titles


class EpubDetector:
    name = "epub"

    def detect(self, doc: LoadedDoc, clean_text: str) -> list[ChapterSpan] | None:
        if doc.fmt != "epub":
            return None
        titles = doc.meta.get("toc_titles") or []
        if len(titles) < 3:
            return None
        return spans_from_titles(clean_text, titles, self.name)
