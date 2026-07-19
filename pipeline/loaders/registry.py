"""Resolve a loader by file extension."""

from __future__ import annotations

import os

from .epub_loader import EpubLoader
from .pdf_loader import PdfLoader
from .text_loader import TextLoader

_LOADERS = [TextLoader(), PdfLoader(), EpubLoader()]


def get_loader(path: str):
    ext = os.path.splitext(path)[1].lower()
    for loader in _LOADERS:
        if ext in loader.exts:
            return loader
    raise ValueError(f"No loader for extension {ext!r} ({path})")
