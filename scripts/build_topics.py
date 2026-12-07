"""Group the canonical tags into topics per lens, for the map `map` mode sends to Claude.

    python -m scripts.build_topics      # -> data/tags/topics.json (one Claude call per lens)

No re-embedding is needed: topics are read only by `map` mode's question writing.
"""

from __future__ import annotations

import asyncio
import json
import statistics

from app.core.settings import get_settings
from app.integrations.llm import USAGE, AsyncLLM
from app.modules.corpus.store import load_units
from app.modules.tags import topics as topics_mod
from app.modules.tags import vocab as vocab_mod


async def main() -> None:
    s = get_settings()
    units = load_units(s.data_dir)
    vocab = vocab_mod.load_vocabulary(s.data_dir)
    vocab_mod.apply(vocab, units)
    topics = await topics_mod.build_topics(units, vocab.tag_lens, AsyncLLM(s))
    target = topics_mod.path(s.data_dir)
    target.write_text(json.dumps({"topics": topics}, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    sizes = [sum(1 for u in units if set(u.tags) & set(d["tags"])) for d in topics.values()]
    print(f"{len(topics)} topics; passages per topic median {statistics.median(sizes):.0f}, "
          f"{sum(1 for n in sizes if n < topics_mod.MIN_PASSAGES)} under {topics_mod.MIN_PASSAGES}")
    print(f"wrote {target}; {USAGE.calls} calls")


if __name__ == "__main__":
    asyncio.run(main())
