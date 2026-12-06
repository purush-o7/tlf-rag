"""Concept units and book metadata, loaded from `data/` into memory.

A concept unit is one atomic idea cut from a book chapter by the dissect step: concept, category,
synopsis, content (the passage), psychology, tags, keywords, signals. Units are read from
`data/processed/<slug>/units/*.json` (one file per dissected passage).
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Book:
    slug: str
    title: str
    author: str
    year: int | None
    source: str
    license: str
    units: int = 0


@dataclass
class Unit:
    id: str                    # "<book>/<chapter>/p<passage>/<n>", stable across reloads
    book: str
    chapter: str
    title: str
    concept: str
    category: str
    synopsis: str
    content: str
    psychology: str = ""
    tags_raw: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)     # canonical, filled by the tag vocabulary

    @property
    def embed_text(self) -> str:
        # Same text the testbed embedded, so cached vectors line up. 16k chars covers every real unit.
        return (self.synopsis + "\n" + self.content)[:16000]


def _str(v) -> str:
    return v if isinstance(v, str) else ""


def load_units(data_dir: Path, slugs: set[str] | None = None) -> list[Unit]:
    units: list[Unit] = []
    for f in sorted(glob.glob(str(data_dir / "processed" / "*" / "units" / "*.json"))):
        slug = Path(f).parts[-3]
        if slugs is not None and slug not in slugs:
            continue
        rec = json.loads(Path(f).read_text(encoding="utf-8"))
        for n, u in enumerate(rec.get("units", [])):
            content = _str(u.get("content"))     # kept unstripped: it is part of the embed text
            if not content.strip():
                continue
            units.append(Unit(
                id=f"{slug}/{rec.get('chapter', '')}/p{int(rec.get('passage', 0)):03d}/{n}",
                book=slug, chapter=_str(rec.get("chapter")),
                title=_str(u.get("title")), concept=_str(u.get("concept")),
                category=_str(u.get("category")) or "general",
                synopsis=_str(u.get("synopsis")), content=content,
                psychology=_str(u.get("psychology")),
                tags_raw=[t for t in (u.get("tags") or []) if isinstance(t, str)],
            ))
    return units


def load_books(data_dir: Path, units: list[Unit]) -> dict[str, Book]:
    """Catalog entries for the books that have units. The catalog is keyed by raw filename."""
    meta = yaml.safe_load((data_dir / "catalog.yaml").read_text(encoding="utf-8")) or {}
    by_slug = {}
    for fn, m in meta.items():
        slug = fn.rsplit(".", 1)[0].removesuffix(".ocr")
        by_slug[m.get("slug") or slug] = m
    counts: dict[str, int] = {}
    for u in units:
        counts[u.book] = counts.get(u.book, 0) + 1
    books = {}
    for slug, n in sorted(counts.items()):
        m = by_slug.get(slug, {})
        books[slug] = Book(slug=slug, title=m.get("title") or slug, author=m.get("author", ""),
                           year=m.get("year"), source=m.get("source", ""),
                           license=m.get("license", ""), units=n)
    return books
