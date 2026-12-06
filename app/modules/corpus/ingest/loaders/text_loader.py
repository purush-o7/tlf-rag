"""Plain-text loader (.txt) — Gutenberg / archive.org OCR dumps / our own OCR output.

A .txt already has a full text layer, so it's a single logical page.
"""

from __future__ import annotations

from ..models import LoadedDoc, Page


class TextLoader:
    exts = (".txt",)

    def load(self, path: str) -> LoadedDoc:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        return LoadedDoc(fmt="txt", pages=[Page(0, text, has_text_layer=True)], meta={"path": path})
