"""Data models shared across the pipeline stages.

The whole pipeline converges heterogeneous inputs (txt / pdf / epub) onto these shapes so every
downstream stage (clean → structure → chapters → …) is format-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BookMeta:
    """One book's identity + provenance (from catalog.yaml, merged with a raw/ scan)."""
    slug: str
    path: str                 # absolute path to the source file
    fmt: str                  # txt | pdf | epub
    title: str
    author: str = ""
    year: int | None = None
    source: str = ""          # gutenberg | archive.org | user-supplied
    license: str = ""         # public-domain | copyrighted
    dimensions: list[str] = field(default_factory=list)   # coverage tags A..M (see COVERAGE.md)
    figures: str = "light"    # heavy | light | none — tactical hint for the Phase 1.5 figure pass


@dataclass
class Page:
    index: int                # 0-based
    text: str
    has_text_layer: bool      # False ⇒ image-only ⇒ OCR candidate


@dataclass
class LoadedDoc:
    fmt: str
    pages: list[Page]
    meta: dict[str, Any] = field(default_factory=dict)   # e.g. pdf reader, epub toc titles

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    @property
    def needs_ocr_pages(self) -> list[int]:
        return [p.index for p in self.pages if not p.has_text_layer]


@dataclass
class ChapterSpan:
    """A detected chapter boundary as [start, end) char offsets into the *clean* text."""
    index: int
    title: str
    start: int
    end: int
    detector: str             # outline | epub | toc | headings | whole


@dataclass
class Chapter:
    index: int
    title: str
    slug: str
    text: str
    char_count: int


@dataclass
class FigurePage:
    """A page carrying a figure caption — the unit the vision pass renders and describes."""
    page: int                 # 0-based page index
    caption: str              # e.g. "Figure 5.2"
    caption_line: str         # the full caption line (often names the pattern)
    context: str              # surrounding page text, for grounding the description
    description: str = ""     # filled by the vision pass
    image_hash: str = ""

