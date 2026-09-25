"""Gold set for retrieval eval — question → expected concept-unit pairs.

Load/save a hand-curated JSON gold set, or have Claude *propose* candidates from an ingested book
(operator then approves). A pair matches a hit by ``expected_unit_id`` (exact) or, as a fallback,
by ``expected_substring`` appearing in the hit's content.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from sqlalchemy import func, select

from app.core.db_engine import db_manager
from app.models.central.book import BookChunk, BookDocument
from app.services.ai.base import LLMMessage, ToolSpec
from app.services.ai.registry import get_llm
from app.core.settings import settings


@dataclass
class GoldPair:
    query: str
    expected_unit_id: str | None = None
    expected_substring: str | None = None
    # Curation metadata. `status` gates whether a pair counts when scoring: an LLM proposes
    # "proposed", a human promotes it to "accepted" or drops it to "rejected". `book`/`snippet`/
    # `tags` exist so the pair can be judged in the file without a database round-trip.
    lens: str | None = None
    status: str = "proposed"
    book: str | None = None
    snippet: str | None = None
    tags: list[str] | None = None
    note: str | None = None


SCORED_STATUSES = ("proposed", "accepted")


def load_goldset(path: str | Path) -> list[GoldPair]:
    """Read a gold set. Accepts a bare list of pairs or a {"lens":…, "pairs":[…]} envelope."""
    data = json.loads(Path(path).read_text())
    rows = data["pairs"] if isinstance(data, dict) else data
    lens = data.get("lens") if isinstance(data, dict) else None
    known = {f for f in GoldPair.__dataclass_fields__}
    out = []
    for row in rows:
        row = {k: v for k, v in row.items() if k in known}
        row.setdefault("lens", lens)
        out.append(GoldPair(**row))
    return out


def save_goldset(pairs: list[GoldPair], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(p) for p in pairs], indent=2))


# ── per-lens gold sets ────────────────────────────────────────────────────────────────────────
# One curated file per retrieval lens instead of one blended set. A single aggregate MRR can hide
# opposite effects — a setting that helps price-action and hurts options averages to "no change" —
# so every setting is scored per lens and only then rolled up.

def lens_goldset_path(root: str | Path, lens: str) -> Path:
    return Path(root) / f"{lens}.json"


def save_lens_goldset(root: str | Path, lens: str, pairs: list[GoldPair], *, style: str) -> Path:
    """Write one lens's set, preserving the curation already recorded for queries that repeat."""
    path = lens_goldset_path(root, lens)
    path.parent.mkdir(parents=True, exist_ok=True)
    prior = {}
    if path.exists():
        for old_pair in load_goldset(path):
            prior[(old_pair.query, old_pair.expected_unit_id)] = old_pair
    merged = []
    for pair in pairs:
        keep = prior.get((pair.query, pair.expected_unit_id))
        if keep is not None:                       # never silently discard a human judgement
            pair.status, pair.note = keep.status, keep.note
        pair.lens = lens
        merged.append(pair)
    # carry forward curated pairs a fresh sample happened to miss
    seen = {(p.query, p.expected_unit_id) for p in merged}
    merged.extend(p for k, p in prior.items() if k not in seen and p.status == "accepted")
    path.write_text(json.dumps(
        {"lens": lens, "style": style, "count": len(merged),
         "pairs": [asdict(p) for p in merged]}, indent=2))
    return path


def load_lens_goldsets(root: str | Path, *, lenses: list[str] | None = None,
                       statuses: tuple[str, ...] = SCORED_STATUSES) -> dict[str, list[GoldPair]]:
    """Load every per-lens set under `root`, keeping only pairs whose status is scoreable."""
    root = Path(root)
    if not root.exists():
        return {}
    out: dict[str, list[GoldPair]] = {}
    for path in sorted(root.glob("*.json")):
        lens = path.stem
        if lenses and lens not in lenses:
            continue
        pairs = [p for p in load_goldset(path)
                 if p.status in statuses and (p.expected_unit_id or p.expected_substring)]
        if pairs:
            out[lens] = pairs
    return out


_PROPOSE_TOOL = ToolSpec(
    name="propose_questions",
    description="One natural retrieval question per passage, answerable by that passage.",
    input_schema={
        "type": "object",
        "properties": {
            "pairs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "unit_id": {"type": "string"},
                        "query": {"type": "string"},
                    },
                    "required": ["unit_id", "query"],
                },
            }
        },
        "required": ["pairs"],
    },
)

_PROPOSE_SYSTEM = (
    "You build a retrieval eval set for a trading-book knowledge base. For each numbered passage, "
    "write ONE natural question a trader might ask that this passage best answers — specific enough "
    "that this passage (not a generic one) is the right hit. Return via the tool."
)

# The production callers do NOT send questions. analyze()'s _lens_query emits a keyword bag
# ("RELIANCE bullish daily uptrend higher-highs Double Bottom"); _psych_query emits a fixed
# template. Scoring retrieval on well-formed questions measures a distribution the engine never
# produces, and biases the result against tag enrichment — whose entire job is routing a query
# that carries no disambiguating keywords of its own.
_PROPOSE_KEYWORDS_SYSTEM = (
    "You build a retrieval eval set for a trading-book knowledge base. The system that queries it "
    "does NOT ask questions — it emits a bag of 6-10 keywords describing a live chart situation, "
    "like 'RELIANCE bullish daily uptrend higher-highs weekly Double Bottom' or 'volume climax "
    "distribution failed breakout resistance'. For each numbered passage, write ONE such keyword "
    "bag — no question mark, no sentence, no stock symbol — that should retrieve that passage. "
    "Use the vocabulary a chart decoder would emit (trend, structure, pattern and state words), "
    "not the passage's own rare phrasing. Return via the tool."
)


async def propose_goldset(document_id: uuid.UUID | None = None, *, n: int = 30,
                          lens: str | None = None, style: str = "question",
                          model: str | None = None) -> list[GoldPair]:
    """Sample up to n units and have Claude write a question for each (operator reviews).

    Pass `lens` to sample only units carrying that retrieval lens, and leave `document_id` None to
    draw from the whole corpus. `style="keywords"` writes queries in the shape analyze() actually
    sends (a chart-situation keyword bag) rather than a well-formed question. Sampling one document at a time gives a set shaped like whichever
    books happen to be longest, which is not the distribution the engine queries in.
    """
    conds = []
    if document_id is not None:
        conds.append(BookChunk.document_id == document_id)
    if lens is not None:
        conds.append(BookChunk.lens == lens)
    async with db_manager.get_session() as s:
        rows = (await s.execute(
            select(BookChunk.id, BookChunk.content, BookChunk.lens, BookChunk.tags,
                   BookDocument.title)
            .join(BookDocument, BookChunk.document_id == BookDocument.id)
            .where(BookDocument.status == "ready", BookDocument.deleted_at.is_(None), *conds)
            .order_by(func.random()).limit(n))).all()
    if not rows:
        return []
    meta = {str(r.id): r for r in rows}
    listing = "\n\n".join(f"[{r.id}]\n{r.content[:600]}" for r in rows)
    llm = await get_llm()          # get_llm is a coroutine — calling it unawaited made this
    resp = await llm.complete(     # function raise on every invocation, so it had never run
        messages=[LLMMessage("user", f"Passages:\n\n{listing}")],
        model=model or settings.book_dissection_model,
        system=_PROPOSE_KEYWORDS_SYSTEM if style == "keywords" else _PROPOSE_SYSTEM,
        tools=[_PROPOSE_TOOL], tool_choice=_PROPOSE_TOOL.name, max_tokens=4096)
    pairs = resp.tool_calls[0].arguments.get("pairs", []) if resp.tool_calls else []
    out = []
    for p in pairs:
        if not (p.get("query") and p.get("unit_id")):
            continue
        row = meta.get(str(p["unit_id"]))
        if row is None:                 # the model echoed an id that was not in the listing
            continue
        out.append(GoldPair(
            query=p["query"], expected_unit_id=str(p["unit_id"]), lens=row.lens,
            book=row.title, tags=list(row.tags or [])[:8],
            snippet=" ".join((row.content or "").split())[:220]))
    return out
