"""Detect chapters from a PDF's embedded outline (bookmarks) — the strongest signal when present."""

from __future__ import annotations

from ..models import ChapterSpan, LoadedDoc
from ._titlematch import spans_from_titles


class OutlineDetector:
    name = "outline"

    def detect(self, doc: LoadedDoc, clean_text: str) -> list[ChapterSpan] | None:
        reader = doc.meta.get("reader")
        if reader is None:
            return None
        try:
            outline = reader.outline
        except Exception:  # noqa: BLE001
            return None
        titles = self._top_level_titles(outline)
        if len(titles) < 3:
            return None
        return spans_from_titles(clean_text, titles, self.name)

    @staticmethod
    def _top_level_titles(outline) -> list[str]:
        """Top-level bookmark titles only (nested lists = sub-sections, skipped)."""
        titles = []
        for item in outline:
            if isinstance(item, list):
                continue
            title = getattr(item, "title", None)
            if title and str(title).strip():
                titles.append(str(title).strip())
        return titles
