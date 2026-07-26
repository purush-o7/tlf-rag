"""The trading-figure description prompt — turns a chart image into text a text-only AI can learn from."""

from __future__ import annotations

from ..models import FigurePage


def build_page_prompt(image_abs: str, fp: FigurePage) -> str:
    """Content-agnostic page prompt for DIAGRAM/SLIDE-centric books (option payoff decks, exchange
    booklets, infographics). The chart-only ``build_prompt`` makes the model reply 'this is not a
    chart' on a strategy slide — which the merge filter then discards. This asks it to describe the
    ACTUAL content (strategy, payoff, table, concept) instead."""
    return (
        f"Read the image at {image_abs}. It is a page from a trading / finance publication.\n"
        f'Page title / leading text: "{fp.caption_line}"\n\n'
        f'Surrounding text (this + adjacent pages):\n"""\n{fp.context}\n"""\n\n'
        "Describe the CONTENT of this page so a TEXT-ONLY AI can learn it WITHOUT seeing the image. "
        "The page may be an options-strategy payoff diagram, an infographic, a table, a worked numeric "
        "example, a chart, or explanatory text — describe whatever is actually there. Capture:\n"
        "- what concept, strategy, or figure the page presents — name it explicitly;\n"
        "- if it's an OPTIONS STRATEGY: the market view, how it's built (legs / strikes / calls-puts), "
        "the payoff shape, max profit / max loss / breakeven, and when to use it;\n"
        "- if it's a chart/diagram: structure, axes, key levels, and what it shows;\n"
        "- any tables or numeric examples — include the actual numbers;\n"
        "- what the page teaches.\n"
        "Do NOT dismiss the page as 'not a chart' — describe its real content. "
        "Output ONLY the description as plain prose (5-9 sentences). No preamble, no markdown headers."
    )


def build_prompt(image_abs: str, fp: FigurePage) -> str:
    return (
        f"Read the image at {image_abs}. It is a page from a technical-analysis / trading book that "
        f"contains {fp.caption}.\n"
        f'Caption on the page: "{fp.caption_line}"\n\n'
        "Surrounding book text (from this and the adjacent pages — the figure is usually explained "
        "here; use it to NAME the pattern correctly and to get tickers, dates, and price levels "
        f'right):\n"""\n{fp.context}\n"""\n\n'
        "Describe the chart(s)/figure(s) on this page so a TEXT-ONLY AI can learn the lesson WITHOUT "
        "ever seeing the image. Cover:\n"
        "- the chart pattern, candlestick, or formation shown — name it explicitly;\n"
        "- the price action / structure (trend, peaks & troughs, breakout, and volume if shown);\n"
        "- any labels, annotations, trendlines, price levels, or measured moves marked on the chart;\n"
        "- what the figure teaches or demonstrates.\n"
        "If the page is actually a TABLE or plain text (not a chart), say so and summarize its data "
        "instead.\n\n"
        "Output ONLY the description as plain prose (5-9 sentences). No preamble, no markdown headers."
    )
