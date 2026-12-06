"""Phase 1.5 orchestrator — figure pages → verbal descriptions, per book.

Tactical + resumable: only figure-caption pages, de-duplicated; each described page is cached to its
own JSON so a re-run skips it (and an interrupted run resumes). ``limit`` caps how many NEW pages a
run describes so you can sample before committing to a whole book. Rendered PNGs are deleted after a
successful description to keep disk lean (re-render is cheap).
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..catalog import PROCESSED_DIR
from ..figures.detect import find_all_pages, find_figure_pages
from ..figures.render import render_page
from ..loaders.registry import get_loader
from ..models import BookMeta
from .api import ApiDescriber
from .claude_code import SessionLimitError
from .prompt import build_page_prompt, build_prompt


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _describe_one(book, fp, fdir, imgdir, describer, dpi, generic=False) -> tuple[str, int, str]:
    """Render + describe one figure page, writing its JSON. Returns (status, page, note).
    ``generic`` uses the content-agnostic prompt (diagram/slide books) instead of the chart prompt."""
    png = os.path.join(imgdir, f"page-{fp.page:04d}.png")
    if not render_page(book.path, fp.page, png, dpi=dpi):
        return ("render_fail", fp.page, "")
    prompt = (build_page_prompt if generic else build_prompt)(os.path.abspath(png), fp)
    desc = describer.describe(os.path.abspath(png), prompt)
    if not desc:
        _rm(png)
        return ("desc_fail", fp.page, fp.caption)
    rec = {"page": fp.page, "caption": fp.caption, "caption_line": fp.caption_line,
           "image_hash": _md5(png), "description": desc}
    with open(os.path.join(fdir, f"page-{fp.page:04d}.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2)
    _rm(png)                                           # keep disk lean; re-render is cheap
    return ("ok", fp.page, desc)


def _rm(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def describe_book(book: BookMeta, *, describer=None, limit: int | None = None, workers: int = 3,
                  dpi: int = 150, all_pages: bool = False, processed_dir: str = PROCESSED_DIR,
                  log=print) -> dict:
    if book.fmt != "pdf":
        log(f"{book.slug}: {book.fmt} has no page raster — figure pass is PDF-only, skipping")
        return {"slug": book.slug, "skipped": book.fmt}

    describer = describer or ApiDescriber()
    doc = get_loader(book.path).load(book.path)
    # diagram/slide-centric books (figures: all, or --all-pages) have unlabeled vector charts →
    # caption detection misses them, so describe EVERY page.
    generic = all_pages or book.figures == "all"
    if generic:
        fig_pages = find_all_pages(doc)
        log(f"  all-pages mode: {len(fig_pages)} pages to describe (generic content prompt)")
    else:
        fig_pages = find_figure_pages(doc)

    bdir = os.path.join(processed_dir, book.slug)
    fdir = os.path.join(bdir, "figures")
    imgdir = os.path.join(fdir, "img")
    os.makedirs(imgdir, exist_ok=True)

    pending = [fp for fp in fig_pages
               if not os.path.exists(os.path.join(fdir, f"page-{fp.page:04d}.json"))]
    if limit is not None:
        pending = pending[:limit]

    described = 0
    limit_hit = False
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {ex.submit(_describe_one, book, fp, fdir, imgdir, describer, dpi, generic): fp
                   for fp in pending}
        for fut in as_completed(futures):
            try:
                status, page, note = fut.result()
            except SessionLimitError as exc:
                limit_hit = True
                log(f"  ⚠ SESSION LIMIT hit ({exc}) — stopping. Resume after it resets.")
                for f in futures:
                    f.cancel()
                break
            if status == "ok":
                described += 1
                log(f"  p{page:>4}: {note[:80]}…")
            else:
                log(f"  p{page:>4}: {status}")

    # refresh the figure index + 05_figures.json (source of truth = the per-page JSONs)
    from ..figures.index import build_index
    idx = build_index(book, processed_dir=processed_dir) or {}
    done = idx.get("described", 0)
    log(f"{book.slug}: {len(fig_pages)} figure pages · {done} described (+{described} this run)")
    return {"slug": book.slug, "figure_pages": len(fig_pages), "described": done,
            "new": described, "limit_hit": limit_hit}
