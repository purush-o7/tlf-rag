"""LLM judge: score one scenario's retrieved set 0-5 and list covered and missing concepts.

Whether a missing concept is a CORPUS gap (absent from the books) or a RETRIEVAL gap (present but not
surfaced) is decided afterwards by searching the corpus text for it (`corpus_hits`).
"""

from __future__ import annotations

import re

from app.integrations.llm import AsyncLLM
from app.modules.corpus.store import Unit

SCHEMA = {
    "type": "object",
    "properties": {
        "relevance": {"type": "integer"},
        "covered": {"type": "array", "items": {"type": "string"}},
        "missing": {"type": "array", "items": {"type": "string"}},
        "note": {"type": "string"},
    },
    "required": ["relevance", "covered", "missing", "note"],
    "additionalProperties": False,
}


def build_prompt(situation: str, expect: str, units: list[tuple[str, str]]) -> str:
    block = "\n".join(f"- {title}: {syn[:160]}" for title, syn in units)
    return (
        "You are evaluating a trading-knowledge RETRIEVAL system. Given a market SITUATION and the "
        "concept units it retrieved, judge how well the set covers what a knowledgeable trader or "
        "analyst would want to read for this situation.\n\n"
        f"SITUATION:\n\"\"\"\n{situation}\n\"\"\"\n\n"
        f"REFERENCE (concepts an expert flagged as ideal; a hint only): {expect}\n\n"
        f"RETRIEVED UNITS:\n{block}\n\n"
        "- relevance: 0 = irrelevant, 3 = usable, 5 = excellent on-target coverage.\n"
        "- covered: key concepts the retrieval got right (short names).\n"
        "- missing: important concepts a good answer needs that are ABSENT from the retrieved set, each "
        "as a 1-3 word canonical name with no qualifiers (good: 'max pain', 'IV crush'). [] if none.\n"
        "- note: one sentence."
    )


async def judge(situation: str, expect: str, units: list[Unit], llm: AsyncLLM,
                effort: str = "low") -> dict:
    d = await llm.json(build_prompt(situation, expect, [(u.concept or u.title, u.synopsis) for u in units]),
                       SCHEMA, effort=effort, max_tokens=8000)
    d["relevance"] = max(0, min(5, int(d.get("relevance", 0))))
    return d


def corpus_blobs(units: list[Unit]) -> list[str]:
    return [" ".join([u.concept, u.synopsis, u.content[:600], " ".join(u.tags_raw)]).lower() for u in units]


def corpus_hits(blobs: list[str], concept: str) -> int:
    c = re.sub(r"\(.*?\)", "", concept.strip().lower())
    c = re.sub(r"\s+", " ", c).strip(" .,-")
    if len(c) < 3:
        return 0
    variants = {c, c.replace(" ", "-"), c.replace("-", " ")}
    pats = [re.compile(r"\b" + re.escape(v) + r"\b") for v in variants]
    return sum(1 for b in blobs if any(p.search(b) for p in pats))
