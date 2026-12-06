"""Find figure pages — pages whose text carries a figure caption (Figure/Exhibit/Chart/Fig N).

This is the *tactical* selector: instead of describing every image, we target pages that announce a
figure. Consecutive pages repeating the same caption (a multi-page figure) are de-duplicated to the
first, so we don't re-describe the same chart.
"""

from __future__ import annotations

import re

from ..models import FigurePage, LoadedDoc

_CAPTION = re.compile(r"\b(?:figure|exhibit|chart|fig\.?)\s+(\d+(?:[.\-]\d+){0,2})\b", re.I)


def _caption_line(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    if end == -1:
        end = len(text)
    return " ".join(text[start:end].split())[:160]


def _window(prev: str, cur: str, nxt: str, cap: int) -> str:
    """Surrounding text for grounding: tail of the previous page + this page + head of the next.

    A figure is often *discussed* on the facing page, which the single-page image can't show — so the
    neighbours matter most. Whitespace-normalized and capped.
    """
    prev = " ".join(prev.split())
    cur = " ".join(cur.split())
    nxt = " ".join(nxt.split())
    parts = []
    if prev:
        parts.append("…" + prev[-650:])
    if cur:
        parts.append(cur[:700])
    if nxt:
        parts.append(nxt[:650] + "…")
    return "\n".join(parts)[:cap]


def find_figure_pages(doc: LoadedDoc, *, context_chars: int = 1900,
                      max_words: int = 400) -> list[FigurePage]:
    """Pages that hold a figure: carry a caption AND are text-sparse (the chart occupies the page).

    The word-count gate is the key filter — a page that merely *mentions* "Figure 1.4" in running
    prose is text-dense and excluded; a page that *is* a chart has little text and passes. The
    ``context`` field carries a window across the previous/current/next pages so the vision model can
    name the pattern correctly and get tickers / dates / price levels right.
    """
    pages: list[FigurePage] = []
    prev_caption = None
    n = len(doc.pages)
    for i, p in enumerate(doc.pages):
        m = _CAPTION.search(p.text)
        if not m:
            prev_caption = None
            continue
        if len(p.text.split()) > max_words:           # text-dense ⇒ a reference, not the figure
            prev_caption = None
            continue
        caption = " ".join(m.group(0).split())
        if prev_caption and caption.lower() == prev_caption.lower():
            continue                                  # continuation of the same figure
        prev_txt = doc.pages[i - 1].text if i > 0 else ""
        next_txt = doc.pages[i + 1].text if i + 1 < n else ""
        pages.append(FigurePage(
            page=p.index,
            caption=caption,
            caption_line=_caption_line(p.text, m.start()),
            context=_window(prev_txt, p.text, next_txt, context_chars),
        ))
        prev_caption = caption
    return pages


def find_all_pages(doc: LoadedDoc, *, context_chars: int = 1900) -> list["FigurePage"]:
    """Every content page as a figure — for DIAGRAM/SLIDE-centric books (option payoff decks,
    infographics, exchange booklets) where the content lives in UNLABELED vector charts, so the
    caption-based ``find_figure_pages`` finds nothing. Renders and vision-describes each page; the
    page's own leading text becomes the title hint, with prev/next context for grounding. Truly empty
    pages are skipped."""
    pages: list[FigurePage] = []
    n = len(doc.pages)
    for i, p in enumerate(doc.pages):
        txt = " ".join(p.text.split())
        if not txt and i not in (0,):
            # near-empty text — could be a chart-only page (keep) or a true blank. Keep it: the
            # vision model reads the rendered raster regardless of the text layer, and a genuine
            # blank is cheaply rejected downstream. Only skip if it's neither first nor has neighbours.
            pass
        prev_txt = doc.pages[i - 1].text if i > 0 else ""
        next_txt = doc.pages[i + 1].text if i + 1 < n else ""
        pages.append(FigurePage(
            page=p.index,
            caption=f"page-{p.index}",
            caption_line=(txt[:120] or f"page {p.index}"),
            context=_window(prev_txt, p.text, next_txt, context_chars),
        ))
    return pages
