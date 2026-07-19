"""PDF loader — extracts text per page and flags pages with no text layer (OCR candidates).

Keeps the pypdf reader in ``meta`` so the outline (bookmark) structure detector can reuse it.
A page counts as having a text layer only if it yields a non-trivial amount of text — this is what
distinguishes a real scanned book (0 chars everywhere) from a normal text PDF.
"""

from __future__ import annotations

import logging

from pypdf import PdfReader

from ..models import LoadedDoc, Page

logging.getLogger("pypdf").setLevel(logging.ERROR)

_MIN_TEXT_CHARS = 20   # a page with fewer than this is treated as image-only / blank


class PdfLoader:
    exts = (".pdf",)

    def load(self, path: str) -> LoadedDoc:
        reader = PdfReader(path)
        pages: list[Page] = []
        for i, pg in enumerate(reader.pages):
            try:
                text = pg.extract_text() or ""
            except Exception:  # noqa: BLE001 — a bad page shouldn't kill the book
                text = ""
            pages.append(Page(i, text, has_text_layer=len(text.strip()) >= _MIN_TEXT_CHARS))
        return LoadedDoc(fmt="pdf", pages=pages, meta={"path": path, "reader": reader})
