"""Splice figure descriptions back into chapter text at their caption anchors.

Writes chapters_annotated/ (chapters + inline figure descriptions) alongside the original chapters/,
so the Phase-2 dissector can read the annotated version when present. Idempotent: rebuilt from the
original chapters + 05_figures.json each run.
"""

from __future__ import annotations

import json
import os
import re

from ..catalog import PROCESSED_DIR
from ..models import BookMeta

# Descriptions where the vision model reports the page holds no chart/table (just prose that's
# already in the chapter text) — skip merging these so annotated chapters stay signal-dense.
# Note: statistics-TABLE descriptions are kept (their data isn't otherwise captured).
_REDUNDANT = re.compile(
    r"(contains no (?:chart|figure|price)|no chart or (?:figure|price)|"
    r"\bis plain text\b|\bplain text only\b|not a chart[^.]*no (?:figure|chart|table))", re.I)


def _is_useful(desc: str) -> bool:
    head = desc[:200]
    return not _REDUNDANT.search(head)


def merge_book(book: BookMeta, *, processed_dir: str = PROCESSED_DIR, log=print) -> int:
    bdir = os.path.join(processed_dir, book.slug)
    figs_path = os.path.join(bdir, "05_figures.json")
    cdir = os.path.join(bdir, "chapters")
    if not os.path.exists(figs_path) or not os.path.isdir(cdir):
        log(f"{book.slug}: nothing to merge (run the figure pass first)")
        return 0

    figs = json.load(open(figs_path, encoding="utf-8"))
    adir = os.path.join(bdir, "chapters_annotated")
    os.makedirs(adir, exist_ok=True)

    # DIAGRAM/SLIDE books (figures: all): the page descriptions ARE the content and there are no
    # captions in the (sparse) text to anchor to — so concatenate the descriptions in page order into
    # a single annotated chapter that the dissector reads directly.
    if getattr(book, "figures", None) == "all":
        useful = [f for f in sorted(figs, key=lambda f: f.get("page", 0)) if _is_useful(f["description"])]
        blocks = [f"[{f.get('caption_line') or f.get('caption')}]\n{f['description']}" for f in useful]
        with open(os.path.join(adir, "00_pages.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n\n".join(blocks))
        log(f"{book.slug}: all-pages merge — {len(useful)} page descriptions → chapters_annotated/")
        return len(useful)

    inserted = 0
    for fn in sorted(os.listdir(cdir)):
        text = open(os.path.join(cdir, fn), encoding="utf-8").read()
        low = text.lower()
        # insert descriptions for captions that appear in this chapter, latest-first so offsets
        # from earlier insertions don't shift later anchor positions.
        anchors = []
        for f in figs:
            if not _is_useful(f["description"]):
                continue
            idx = low.find(f["caption"].lower())
            if idx != -1:
                anchors.append((idx, f))
        for idx, f in sorted(anchors, key=lambda a: a[0], reverse=True):
            eol = text.find("\n", idx)
            if eol == -1:
                eol = len(text)
            block = f"\n\n[FIGURE — {f['caption_line']}]\n{f['description']}\n"
            text = text[:eol] + block + text[eol:]
            inserted += 1
        with open(os.path.join(adir, fn), "w", encoding="utf-8") as fh:
            fh.write(text)

    log(f"{book.slug}: merged {inserted} figure descriptions → chapters_annotated/")
    return inserted
