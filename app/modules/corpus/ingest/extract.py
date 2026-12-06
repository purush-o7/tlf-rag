"""ChapterExtractor — slice clean text by the detected spans into Chapter objects."""

from __future__ import annotations

import re

from .models import Chapter, ChapterSpan


def slugify(s: str, fallback: str = "section") -> str:
    s = re.sub(r"[^\w\s-]", "", s.lower()).strip()
    s = re.sub(r"[\s_-]+", "-", s)
    return s[:60].strip("-") or fallback


class ChapterExtractor:
    def extract(self, clean_text: str, spans: list[ChapterSpan]) -> list[Chapter]:
        chapters: list[Chapter] = []
        for sp in spans:
            body = clean_text[sp.start:sp.end].strip()
            if not body:
                continue
            chapters.append(Chapter(
                index=sp.index,
                title=sp.title,
                slug=slugify(sp.title, f"section-{sp.index:02d}"),
                text=body,
                char_count=len(body),
            ))
        return chapters
