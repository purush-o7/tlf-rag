"""Figure index — a per-book JSON map of every figure: page, caption, done/pending, chart-vs-table,
and the description. This is the durable record downstream stages read (resume-safe, rebuilt from the
per-page JSONs, which are the source of truth).

Writes, per book:
  processed/<slug>/figures/index.json   — full map (detected figures, described or pending)
  processed/<slug>/05_figures.json      — just the described records (what merge consumes)
And a corpus roll-up:
  processed/figures_index.json          — coverage per book + totals
"""

from __future__ import annotations

import json
import os
import re

from ..catalog import PROCESSED_DIR, load_catalog
from ..loaders.registry import get_loader
from .detect import find_figure_pages

# A description the vision model flagged as "no chart here" (redundant prose). Tables are kept.
_NO_CHART = re.compile(
    r"(contains no (?:chart|figure|price)|no chart or (?:figure|price)|"
    r"\bis plain text\b|\bplain text only\b|not a chart[^.]*no (?:figure|chart|table))", re.I)


def _is_chart(desc: str) -> bool:
    return not _NO_CHART.search(desc[:200])


def build_index(book, *, processed_dir: str = PROCESSED_DIR) -> dict | None:
    if book.fmt != "pdf":
        return None
    bdir = os.path.join(processed_dir, book.slug)
    fdir = os.path.join(bdir, "figures")
    if not os.path.isdir(bdir):
        return None

    doc = get_loader(book.path).load(book.path)
    fig_pages = find_figure_pages(doc)

    described: dict[int, dict] = {}
    if os.path.isdir(fdir):
        for fn in os.listdir(fdir):
            if fn.startswith("page-") and fn.endswith(".json"):
                rec = json.load(open(os.path.join(fdir, fn), encoding="utf-8"))
                described[rec["page"]] = rec

    figures, charts = [], 0
    for fp in fig_pages:
        rec = described.get(fp.page)
        if rec:
            is_chart = _is_chart(rec["description"])
            charts += is_chart
            figures.append({"page": fp.page, "caption": fp.caption, "caption_line": fp.caption_line,
                            "described": True, "is_chart": is_chart, "description": rec["description"]})
        else:
            figures.append({"page": fp.page, "caption": fp.caption,
                            "caption_line": fp.caption_line, "described": False})

    detected_pages = {fp.page for fp in fig_pages}
    done_of_detected = len(detected_pages & described.keys())
    idx = {
        "slug": book.slug, "title": book.title, "figures_hint": book.figures,
        "detected": len(fig_pages), "described": done_of_detected,
        "pending": len(fig_pages) - done_of_detected,
        "charts": charts, "tables_or_text": done_of_detected - charts,
        "complete": done_of_detected >= len(fig_pages) and len(fig_pages) > 0,
        "figures": figures,
    }

    os.makedirs(fdir, exist_ok=True)
    with open(os.path.join(fdir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(idx, fh, ensure_ascii=False, indent=2)
    # 05_figures.json = the described records (what merge reads) — kept fresh even mid-book
    with open(os.path.join(bdir, "05_figures.json"), "w", encoding="utf-8") as fh:
        json.dump(list(described.values()), fh, ensure_ascii=False, indent=2)
    return idx


def build_corpus_index(*, processed_dir: str = PROCESSED_DIR) -> dict:
    books, td, dd, pp, cc = [], 0, 0, 0, 0
    for b in load_catalog():
        idx = build_index(b, processed_dir=processed_dir)
        if idx is None:
            continue
        books.append({k: idx[k] for k in
                      ("slug", "detected", "described", "pending", "charts", "complete")})
        td += idx["detected"]; dd += idx["described"]; pp += idx["pending"]; cc += idx["charts"]
    summary = {"books": books,
               "totals": {"detected": td, "described": dd, "pending": pp, "charts": cc}}
    with open(os.path.join(processed_dir, "figures_index.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary
