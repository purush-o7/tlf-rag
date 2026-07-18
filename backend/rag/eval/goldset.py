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
from app.models.central.book import BookChunk
from app.services.ai.base import LLMMessage, ToolSpec
from app.services.ai.registry import get_llm
from app.core.settings import settings


@dataclass
class GoldPair:
    query: str
    expected_unit_id: str | None = None
    expected_substring: str | None = None


def load_goldset(path: str | Path) -> list[GoldPair]:
    data = json.loads(Path(path).read_text())
    return [GoldPair(**row) for row in data]


def save_goldset(pairs: list[GoldPair], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(p) for p in pairs], indent=2))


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


async def propose_goldset(document_id: uuid.UUID, *, n: int = 30, model: str | None = None) -> list[GoldPair]:
    """Sample up to n units from a book and have Claude write a question for each (operator reviews)."""
    async with db_manager.get_session() as s:
        rows = (await s.execute(
            select(BookChunk.id, BookChunk.content)
            .where(BookChunk.document_id == document_id)
            .order_by(func.random()).limit(n))).all()
    if not rows:
        return []
    listing = "\n\n".join(f"[{r.id}]\n{r.content[:600]}" for r in rows)
    resp = await get_llm().complete(
        messages=[LLMMessage("user", f"Passages:\n\n{listing}")],
        model=model or settings.book_dissection_model, system=_PROPOSE_SYSTEM,
        tools=[_PROPOSE_TOOL], tool_choice=_PROPOSE_TOOL.name, max_tokens=4096)
    pairs = resp.tool_calls[0].arguments.get("pairs", []) if resp.tool_calls else []
    return [GoldPair(query=p["query"], expected_unit_id=str(p["unit_id"]))
            for p in pairs if p.get("query") and p.get("unit_id")]
