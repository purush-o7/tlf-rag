"""Retrieval types + the shared hit shape.

A ``Hit`` is a matched concept-unit (the small, precise thing) *plus* its parent section text
(the big context — small-to-big) and a full citation so the agent can attribute the principle
and frame its era.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Hit:
    unit_id: str
    document_id: str
    score: float
    title: str | None
    synopsis: str | None
    concepts: list[str]
    content: str            # the concept-unit text (what matched)
    parent_text: str        # the enclosing section (small-to-big context)
    # citation
    book_title: str
    author: str | None
    era: int | None         # published_year
    chapter: str | None

    def to_dict(self) -> dict:
        return {
            "unit_id": self.unit_id, "document_id": self.document_id, "score": self.score,
            "title": self.title, "synopsis": self.synopsis, "concepts": self.concepts,
            "content": self.content, "parent_text": self.parent_text,
            "book_title": self.book_title, "author": self.author, "era": self.era,
            "chapter": self.chapter,
        }


class Retriever(Protocol):
    async def search(self, query: str, *, k: int, min_score: float) -> list[Hit]:
        ...
