"""ChapterDetector protocol — the 'index finder'.

Each detector inspects a book and returns chapter boundaries as char-offset spans into the clean
text, or ``None`` if it can't apply (so the registry falls through to the next strategy).
"""

from __future__ import annotations

from typing import Protocol

from ..models import ChapterSpan, LoadedDoc


class ChapterDetector(Protocol):
    name: str

    def detect(self, doc: LoadedDoc, clean_text: str) -> list[ChapterSpan] | None:
        ...
