"""Compose the right cleaners for a book's source, then run them in order."""

from __future__ import annotations

from .archive_ocr import ArchiveOcrCleaner
from .common import CommonCleaner
from .gutenberg import GutenbergCleaner


def build_chain(source: str) -> list:
    chain = []
    if source == "gutenberg":
        chain.append(GutenbergCleaner())
    if source == "archive.org":
        chain.append(ArchiveOcrCleaner())
    chain.append(CommonCleaner())   # always last
    return chain


def clean_text(text: str, source: str) -> tuple[str, list[str]]:
    """Return (clean_text, [cleaner names applied])."""
    chain = build_chain(source)
    for cleaner in chain:
        text = cleaner.clean(text)
    return text, [c.name for c in chain]
