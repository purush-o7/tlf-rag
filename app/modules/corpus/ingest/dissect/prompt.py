"""The Phase-2 dissection prompt — a passage → tagged concept-units (the concept-layer schema).

Each unit is a coherent chunk about ONE idea, carrying both the retrieval text (`content`) and the
structured concept metadata (name, category, tags, signals, psychology, search keywords) that powers
the AI's match + keyword-expansion loop (see CONCEPT_LAYER.md).
"""

from __future__ import annotations

CATEGORIES = [
    "reversal", "continuation", "candlestick", "volume", "price-action",
    "trend-framework", "indicator", "psychology", "behavioral-bias",
    "risk", "options", "india-context", "general",
]


def build_prompt(passage: str, *, book_title: str, author: str, era) -> str:
    cats = ", ".join(CATEGORIES)
    return (
        "You are building a structured trading-knowledge base (a tagged 'concept layer'). Below is a "
        f'passage from "{book_title}" by {author} (published {era}). Segment it into 1–5 CONCEPT '
        "UNITS — each a coherent chunk about ONE idea, pattern, or concept — and output JSON.\n\n"
        "For EACH unit, output an object with these fields:\n"
        '- "title": short descriptive title of the unit\n'
        '- "concept": the canonical pattern/concept name if the unit is about a specific one '
        '(e.g. "Head and Shoulders Top", "Wyckoff Accumulation", "Loss Aversion", "Bull Flag"), '
        "else null\n"
        f'- "category": exactly one of [{cats}]\n'
        '- "tags": 3–8 lowercase tags (direction e.g. bullish/bearish/neutral; structure e.g. '
        "neckline/breakout/pullback/gap; behaviour e.g. accumulation/distribution/capitulation/fear/"
        "greed; timeframe; instrument)\n"
        '- "synopsis": 1–2 sentence summary of what this unit teaches\n'
        '- "signals": list of concrete things to look for to identify/apply it (empty list if n/a)\n'
        '- "psychology": the crowd or individual psychology behind it (empty string if n/a)\n'
        '- "keywords": {"chart": [...], "news_sentiment": [...]} — search terms this concept implies, '
        "for expanding chart scans and news/sentiment queries\n"
        '- "content": the verbatim passage text belonging to this unit\n\n'
        "RULES:\n"
        "- Base everything ONLY on the passage — do not invent facts, numbers, or reliability stats.\n"
        "- Preserve any [FIGURE — …] chart descriptions inside the content they belong to.\n"
        "- If the passage is front-matter, an index, a table of contents, or OCR noise, output [].\n"
        "- Output ONLY a JSON array of unit objects. No markdown fences, no prose, no commentary.\n\n"
        "PASSAGE:\n"
        '"""\n'
        f"{passage}\n"
        '"""'
    )
