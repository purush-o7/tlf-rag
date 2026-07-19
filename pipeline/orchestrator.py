"""BookPipeline — run the Phase-1 stages for one book, writing artifacts to its own folder.

Stages: load → (ocr, if fully scanned) → clean → structure → chapters → manifest.
Each book's outputs live under processed/<slug>/. Idempotent: a book with an up-to-date manifest is
skipped unless ``force=True``.
"""

from __future__ import annotations

import json
import os
import time

from .catalog import PROCESSED_DIR
from .cleaning.chain import clean_text as run_clean
from .extract import ChapterExtractor
from .loaders.registry import get_loader
from .models import BookMeta
from .ocr import tesseract
from .ocr.detector import is_scanned, pages_needing_ocr
from .structure.registry import detect_structure

STAGE_VERSION = 1   # bump to invalidate all manifests when the pipeline logic changes


class BookPipeline:
    def __init__(self, processed_dir: str = PROCESSED_DIR) -> None:
        self.processed_dir = processed_dir

    def out_dir(self, book: BookMeta) -> str:
        return os.path.join(self.processed_dir, book.slug)

    def is_done(self, book: BookMeta) -> bool:
        mf = os.path.join(self.out_dir(book), "manifest.json")
        if not os.path.exists(mf):
            return False
        try:
            return json.load(open(mf)).get("stage_version") == STAGE_VERSION
        except Exception:  # noqa: BLE001
            return False

    def run(self, book: BookMeta, *, force: bool = False) -> dict:
        if self.is_done(book) and not force:
            return {"slug": book.slug, "skipped": True}

        out = self.out_dir(book)
        os.makedirs(os.path.join(out, "chapters"), exist_ok=True)
        t0 = time.time()

        # 1) load ------------------------------------------------------------
        doc = get_loader(book.path).load(book.path)

        # 2) OCR (only fully-scanned books; scattered image pages are figures) ---
        ocr_pages = 0
        if book.fmt == "pdf" and is_scanned(doc):
            need = pages_needing_ocr(doc)
            texts = tesseract.ocr_pdf_pages(book.path, need)
            for idx, txt in texts.items():
                doc.pages[idx].text = txt
                doc.pages[idx].has_text_layer = True
            ocr_pages = len(texts)

        raw_text = doc.text
        _write(os.path.join(out, "01_raw.txt"), raw_text)
        if book.fmt == "pdf":
            _write_json(os.path.join(out, "01_pages.json"),
                        [{"page": p.index, "has_text_layer": p.has_text_layer, "chars": len(p.text)}
                         for p in doc.pages])

        # 3) clean -----------------------------------------------------------
        clean, cleaners = run_clean(raw_text, book.source)
        _write(os.path.join(out, "02_clean.txt"), clean)

        # 4) structure (the index finder) -----------------------------------
        spans = detect_structure(doc, clean)
        detector = spans[0].detector if spans else "whole"
        _write_json(os.path.join(out, "03_structure.json"),
                    [{"index": s.index, "title": s.title, "start": s.start, "end": s.end,
                      "chars": s.end - s.start, "detector": s.detector} for s in spans])

        # 5) chapters --------------------------------------------------------
        chapters = ChapterExtractor().extract(clean, spans)
        # clear stale chapter files
        cdir = os.path.join(out, "chapters")
        for old in os.listdir(cdir):
            os.remove(os.path.join(cdir, old))
        for ch in chapters:
            _write(os.path.join(cdir, f"{ch.index:02d}_{ch.slug}.txt"),
                   f"# {ch.title}\n\n{ch.text}")

        # 6) manifest --------------------------------------------------------
        manifest = {
            "stage_version": STAGE_VERSION,
            "slug": book.slug, "title": book.title, "author": book.author, "year": book.year,
            "source": book.source, "license": book.license, "fmt": book.fmt,
            "dimensions": book.dimensions, "figures": book.figures,
            "pages": len(doc.pages), "ocr_pages": ocr_pages, "scanned": book.fmt == "pdf" and is_scanned(doc),
            "cleaners": cleaners,
            "detector": detector, "chapters": len(chapters),
            "raw_chars": len(raw_text), "clean_chars": len(clean),
            "chapter_titles": [c.title for c in chapters][:60],
            "elapsed_s": round(time.time() - t0, 2),
        }
        _write_json(os.path.join(out, "manifest.json"), manifest)
        return manifest


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
