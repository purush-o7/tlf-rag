"""LLM tag taxonomy: canonicalise the lexical tag forms and give each canonical tag one lens.

Batched map-reduce. A single global pass over-merges (fear, panic and capitulation collapse into one),
so tags are grouped by their dominant unit category, each batch is canonicalised on its own, and the
batches are unioned. Merging is meant to be light: the retrieval step resolves phrases against the
embedded tags, so a granular vocabulary is safe.

Outputs the two maps `vocab.load_vocabulary` reads, plus the full taxonomy for inspection.
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from typing import Iterable

from app.integrations.llm import AsyncLLM
from app.modules.tags.lenses import LENS_NAMES, lens_block
from app.modules.tags.normalize import STOP, is_noise, lex

BATCH = 300

SCHEMA = {
    "type": "object",
    "properties": {
        "canonicals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "lens": {"type": "string", "enum": LENS_NAMES},
                    "variants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "lens", "variants"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["canonicals"],
    "additionalProperties": False,
}


def _prompt(category: str, rows: list[tuple[str, int]]) -> str:
    listing = "\n".join(f"{t}\t{n}" for t, n in rows)
    return (
        "You are building a tag vocabulary for a retrieval system over trading and market-psychology "
        f"books. Below are {len(rows)} tags (tag<TAB>frequency) from units whose category is "
        f"'{category}'.\n\n"
        "Group tags that mean the SAME concept under one canonical name (lowercase, hyphenated, the "
        "clearest common form). Merge only true synonyms and spelling variants; keep distinct concepts "
        "apart even when related (fear != panic != capitulation; double-top != triple-top). Every input "
        "tag must appear in exactly one group's variants, spelled exactly as given.\n\n"
        f"Give each canonical tag the ONE lens it belongs to:\n{lens_block()}\n\n"
        f"TAGS:\n{listing}"
    )


def _batches(units: Iterable[tuple[list[str], str]]) -> list[tuple[str, list[tuple[str, int]]]]:
    freq: Counter = Counter()
    cats: dict[str, Counter] = defaultdict(Counter)
    for tags, cat in units:
        for t in tags:
            L = lex(t)
            if L and L not in STOP and not is_noise(L):
                freq[L] += 1
                cats[L][cat] += 1
    by_cat: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for L, n in freq.items():
        by_cat[cats[L].most_common(1)[0][0]].append((L, n))
    out = []
    for cat, rows in sorted(by_cat.items()):
        rows.sort(key=lambda r: (-r[1], r[0]))
        for i in range(0, len(rows), BATCH):
            out.append((cat, rows[i:i + BATCH]))
    return out


async def build_taxonomy(units: list[tuple[list[str], str]], llm: AsyncLLM, *, concurrency: int = 4,
                         log=print) -> tuple[dict[str, str | None], dict[str, str], dict]:
    """Returns (raw -> canonical, canonical -> lens, {"canonicals": {name: {lens, variants}}})."""
    batches = _batches(units)
    sem = asyncio.Semaphore(concurrency)

    async def run(cat, rows):
        async with sem:
            d = await llm.json(_prompt(cat, rows), SCHEMA, effort="medium", max_tokens=32000)
            log(f"  {cat}: {len(rows)} tags -> {len(d['canonicals'])} canonicals")
            return rows, d["canonicals"]

    log(f"taxonomy: {len(batches)} batches")
    results = await asyncio.gather(*(run(c, r) for c, r in batches))

    canon: dict[str, dict] = {}
    lex_to_canon: dict[str, str] = {}
    for rows, groups in results:
        asked = {t for t, _ in rows}
        for g in groups:
            name = lex(g["name"]) or g["name"]
            entry = canon.setdefault(name, {"lens": g["lens"], "variants": []})
            for v in g["variants"]:
                if v in asked and v not in lex_to_canon:
                    lex_to_canon[v] = name
                    entry["variants"].append(v)
        for t in asked - set(lex_to_canon):          # anything the model skipped stands alone
            lex_to_canon[t] = t
            canon.setdefault(t, {"lens": groups[0]["lens"] if groups else "news-reaction",
                                 "variants": [t]})

    raw_to_canon: dict[str, str | None] = {}
    for tags, _ in units:
        for t in tags:
            raw_to_canon[t] = lex_to_canon.get(lex(t))
    tag_lens = {c: d["lens"] for c, d in canon.items()}
    return raw_to_canon, tag_lens, {"canonicals": canon}
