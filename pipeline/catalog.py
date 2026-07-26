"""Build the book list by scanning raw/ and merging metadata from catalog.yaml (keyed by filename).

Files present but absent from catalog.yaml still load, with metadata derived from the filename
convention ``author-year-title.ext`` — so a newly-dropped book works without editing the catalog.
"""

from __future__ import annotations

import os
import re

import yaml

from .models import BookMeta

BOOKS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # …/books
RAW_DIR = os.path.join(BOOKS_DIR, "raw")
PROCESSED_DIR = os.path.join(BOOKS_DIR, "processed")
CATALOG_YAML = os.path.join(BOOKS_DIR, "catalog.yaml")

_EXTS = {".txt", ".pdf", ".epub"}


def _slug_from(fn: str) -> str:
    return re.sub(r"\.(ocr\.)?(txt|pdf|epub)$", "", fn, flags=re.I)


def _fmt_from(fn: str) -> str:
    ext = os.path.splitext(fn)[1].lower()
    return "txt" if ext == ".txt" else ext.lstrip(".")


def _default_source(path: str) -> str:
    return "user-supplied" if "user-supplied" in path else ""


def _scan() -> list[tuple[str, str]]:
    out = []
    for sub in ("public-domain", "user-supplied", "official-free", "web-sourced"):
        d = os.path.join(RAW_DIR, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.startswith(".") or fn.startswith("_"):
                continue
            if os.path.splitext(fn)[1].lower() in _EXTS:
                out.append((fn, os.path.join(d, fn)))
    return out


def load_catalog() -> list[BookMeta]:
    meta: dict = {}
    if os.path.exists(CATALOG_YAML):
        meta = yaml.safe_load(open(CATALOG_YAML, encoding="utf-8")) or {}

    books: list[BookMeta] = []
    for fn, path in _scan():
        m = meta.get(fn, {})
        lic = m.get("license") or ("public-domain" if "public-domain" in path else "copyrighted")
        books.append(BookMeta(
            slug=m.get("slug") or _slug_from(fn),
            path=path,
            fmt=_fmt_from(fn),
            title=m.get("title") or _slug_from(fn),
            author=m.get("author", ""),
            year=m.get("year"),
            source=m.get("source") or _default_source(path),
            license=lic,
            dimensions=m.get("dimensions") or [],
            figures=m.get("figures") or "light",
        ))
    return books


def get_book(slug: str) -> BookMeta | None:
    return next((b for b in load_catalog() if b.slug == slug), None)
