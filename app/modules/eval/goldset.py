"""Goldset: one generated question per sampled unit, with that unit as the answer to find.

Sampling is stratified by book (proportional, at least `min_per_book`), skips very short units, and is
seeded, so the set is reproducible. The question writer is told not to reuse the unit's distinctive
wording or concept name, to keep the task from collapsing into string matching. A question generated
from one unit can still be answered by a near-duplicate unit elsewhere, so strict recall@k is a lower
bound on retrieval quality.
"""

from __future__ import annotations

import asyncio
import random
from collections import defaultdict

from app.integrations.llm import AsyncLLM
from app.modules.corpus.store import Unit

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "question": {"type": "string"}},
                "required": ["id", "question"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def sample_units(units: list[Unit], n: int, *, min_per_book: int = 5, min_chars: int = 400,
                 seed: int = 13) -> list[Unit]:
    rng = random.Random(seed)
    by_book: dict[str, list[Unit]] = defaultdict(list)
    for u in units:
        if len(u.content.strip()) >= min_chars:
            by_book[u.book].append(u)
    total = sum(len(v) for v in by_book.values())
    picked: list[Unit] = []
    for book, pool in sorted(by_book.items()):
        want = max(min_per_book, round(n * len(pool) / total))
        picked += rng.sample(pool, min(want, len(pool)))
    rng.shuffle(picked)
    return picked


def _prompt(batch: list[Unit]) -> str:
    blocks = "\n\n".join(
        f"ID: {u.id}\nCONCEPT: {u.concept}\nPASSAGE:\n{u.content.strip()[:2500]}" for u in batch)
    return (
        "Each passage below comes from a trading or market-psychology book. For each one, write ONE "
        "question a curious trader might ask whose answer is in that passage.\n"
        "- 10-25 words, natural, as a person would phrase it without having read the passage.\n"
        "- Do NOT reuse the passage's distinctive phrases, names of people, or the concept label.\n"
        "- The question must be answerable from the passage alone.\n"
        "Return one item per ID, using the ID exactly as given.\n\n" + blocks)


async def generate(units: list[Unit], llm: AsyncLLM, *, batch_size: int = 8, concurrency: int = 4,
                   log=print) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    batches = [units[i:i + batch_size] for i in range(0, len(units), batch_size)]

    async def run(batch):
        async with sem:
            d = await llm.json(_prompt(batch), SCHEMA, effort="low", max_tokens=8000)
            ids = {u.id for u in batch}
            items = [{"id": it["id"], "question": it["question"].strip()}
                     for it in d["items"] if it["id"] in ids and it["question"].strip()]
            log(f"  goldset batch: {len(items)}/{len(batch)}")
            return items

    out = []
    for items in await asyncio.gather(*(run(b) for b in batches)):
        out += items
    by_id = {u.id: u for u in units}
    return [{"question": it["question"], "relevant": [it["id"]], "book": by_id[it["id"]].book}
            for it in out]
