"""Build the in-memory index's vectors and save them to data/index/.

    python -m scripts.build_index                   # embed what is not cached (needs VOYAGE_API_KEY)
    python -m scripts.build_index --seed-cache DIR  # first copy matching vectors from another cache

The per-text cache key is sha256(provider, model, input_type, text), so a cache built by the original
testbed (same key) can seed this one and no text is embedded twice.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
from pathlib import Path

from app.core.settings import get_settings
from app.integrations.embeddings import Voyage, cache_key
from app.modules.corpus.store import load_units
from app.modules.retrieval.index import build_index
from app.modules.tags import vocab as vocab_mod


def seed(src: Path) -> None:
    s = get_settings()
    units = load_units(s.data_dir)
    vocab = vocab_mod.load_vocabulary(s.data_dir)
    vocab_mod.apply(vocab, units)
    tags, _ = vocab_mod.tag_index(vocab, units, s.min_tag_freq)
    dst = s.cache_dir / "embeddings"
    dst.mkdir(parents=True, exist_ok=True)
    found = 0
    texts = [u.embed_text for u in units] + tags
    for t in texts:
        name = f"{cache_key(t, 'document', s.embed_model)}.npy"
        if (src / name).exists() and not (dst / name).exists():
            shutil.copy2(src / name, dst / name)
            found += 1
    print(f"seeded {found} of {len(texts)} vectors from {src}")


async def main(args) -> None:
    if args.seed_cache:
        seed(Path(args.seed_cache))
    s = get_settings()
    voyage = Voyage(s)
    try:
        index = await build_index(s, voyage, log=print)
    finally:
        await voyage.aclose()
    print(f"index: {len(index.units)} units x {index.unit_mat.shape[1]} dims, {len(index.tags)} tags "
          f"-> {s.index_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-cache", help="directory of .npy vectors keyed like data/cache/embeddings")
    asyncio.run(main(ap.parse_args()))
