"""Topics: a coarse layer over the canonical tags, sized for this corpus, for the map Claude reads.

The canonical tags are deliberately fine (the taxonomy merges only true synonyms), which suits vector
matching but makes a poor map: about 900 tags, half of them on two or three passages. For each lens,
Claude groups that lens's tags into a handful of topics a reader would recognise, each meant to cover
at least MIN_PASSAGES passages. A unit belongs to a topic when it carries any of the topic's tags.

The fine tags are unchanged underneath; only `map` mode reads the topics (`map_terms="topics"`).
Stored in `data/tags/topics.json` as {"topics": {name: {"lens", "tags"}}}.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from app.integrations.llm import AsyncLLM
from app.modules.corpus.store import Unit
from app.modules.tags.lenses import LENSES

MIN_TOPICS, MAX_TOPICS, MIN_PASSAGES = 6, 15, 5

SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "tags"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["topics"],
    "additionalProperties": False,
}


def path(data_dir: Path) -> Path:
    return data_dir / "tags" / "topics.json"


def load_topics(data_dir: Path) -> dict[str, dict]:
    p = path(data_dir)
    return json.loads(p.read_text())["topics"] if p.exists() else {}


def lens_tags(units: list[Unit], tag_lens: dict[str, str]) -> dict[str, list[tuple[str, int]]]:
    """Per lens, every canonical tag the units carry with its passage count, most-used first."""
    counts = Counter(t for u in units for t in dict.fromkeys(u.tags))
    out: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for t, n in counts.items():
        if tag_lens.get(t) in LENSES:
            out[tag_lens[t]].append((t, n))
    return {lens: sorted(rows, key=lambda r: (-r[1], r[0])) for lens, rows in out.items()}


def prompt(lens: str, rows: list[tuple[str, int]], n_units: int) -> str:
    listing = "\n".join(f"{t}\t{n}" for t, n in rows)
    return (
        f"A knowledge base of {n_units} passages from trading and market-psychology books is tagged with "
        f"fine-grained topic tags. Below are the {len(rows)} tags (tag<TAB>passages) in the lens "
        f"'{lens}' ({LENSES[lens]}).\n\n"
        f"Group them into {MIN_TOPICS}-{MAX_TOPICS} TOPICS: the subjects a reader would look up in this "
        "lens. Each topic should cover a real body of material: aim for at least "
        f"{MIN_PASSAGES} passages per topic (the passage counts of its tags add up to roughly that), so "
        "fold rare tags into the topic they are closest to. Name each topic in 1-3 words, lowercase and "
        "hyphenated, the way a trading book's index would (e.g. `stop-losses`, `bull-market-tops`). Put "
        "every tag in exactly one topic, spelled exactly as given; use fewer topics if the lens has "
        "little material.\n\n"
        f"TAGS:\n{listing}"
    )


def _name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.strip().lower()).strip("-")


def assemble(results: dict[str, list[dict]], rows: dict[str, list[tuple[str, int]]]) -> dict[str, dict]:
    """{topic: {"lens", "tags"}}. Each tag goes to the first topic that lists it; a tag the model left
    out joins its lens's largest topic; topic names are unique across lenses."""
    topics: dict[str, dict] = {}
    for lens in LENSES:
        asked = {t for t, _ in rows.get(lens, [])}
        seen: set[str] = set()
        mine: list[str] = []
        for g in results.get(lens, []):
            tags = [t for t in g.get("tags", []) if t in asked and t not in seen]
            name = _name(g.get("name", ""))
            if not tags or not name:
                continue
            seen.update(tags)
            if name in topics and topics[name]["lens"] != lens:
                name = f"{name}-{lens}"
            topics.setdefault(name, {"lens": lens, "tags": []})["tags"] += tags
            if name not in mine:
                mine.append(name)
        left = [t for t, _ in rows.get(lens, []) if t not in seen]
        if left and mine:
            biggest = max(mine, key=lambda n: len(topics[n]["tags"]))
            topics[biggest]["tags"] += left
    return topics


async def build_topics(units: list[Unit], tag_lens: dict[str, str], llm: AsyncLLM, *,
                       concurrency: int = 4, log=print) -> dict[str, dict]:
    rows = lens_tags(units, tag_lens)
    sem = asyncio.Semaphore(concurrency)

    async def one(lens: str):
        async with sem:
            d = await llm.json(prompt(lens, rows[lens], len(units)), SCHEMA, effort="medium",
                               max_tokens=32000)
            log(f"  {lens}: {len(rows[lens])} tags -> {len(d.get('topics', []))} topics")
            return lens, d.get("topics", [])

    results = dict(await asyncio.gather(*(one(lens) for lens in LENSES if rows.get(lens))))
    return assemble(results, rows)
