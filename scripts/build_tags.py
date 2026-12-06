"""Rebuild the tag vocabulary from the units' raw tags.

    python -m scripts.build_tags --mechanical   # lexical + stoplist + embedding-cluster dedupe
                                                #   -> data/tags/tag_map.json, tag_vocab.json
    python -m scripts.build_tags --llm          # LLM taxonomy with a lens per canonical tag
                                                #   -> data/tags/tag_map_v2.json, tag_lens_v2.json,
                                                #      tag_taxonomy_llm.json  (the maps retrieval uses)

Rebuild the index afterwards: python -m scripts.build_index
"""

from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np

from app.core.settings import get_settings
from app.integrations.embeddings import Voyage
from app.integrations.llm import USAGE, AsyncLLM
from app.modules.corpus.store import load_units
from app.modules.tags.normalize import STOP, is_noise, lex, normalize
from app.modules.tags.taxonomy import build_taxonomy


def _write(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


async def main(args) -> None:
    s = get_settings()
    units = load_units(s.data_dir)
    pairs = [(u.tags_raw, u.category) for u in units]
    out = s.data_dir / "tags"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(units)} units, {len({t for tags, _ in pairs for t in tags})} distinct raw tags")

    if args.mechanical:
        # normalize() takes a sync embed function, so embed every candidate lexical form up front
        # (the forms it keeps are a subset: plural merges map onto forms that already exist).
        voyage = Voyage(s)
        try:
            forms = sorted({f for tags, _ in pairs for t in tags if (f := lex(t))
                            and f not in STOP and not is_noise(f)})
            by_form = dict(zip(forms, await voyage.embed(forms, input_type="document", log=print)))
        finally:
            await voyage.aclose()
        raw_to_canon, vocab = normalize(pairs, lambda live: np.stack([by_form[L] for L in live]))
        _write(out / "tag_map.json", raw_to_canon)
        _write(out / "tag_vocab.json", vocab)
        print(f"mechanical: {len(vocab)} canonical tags")

    if args.llm:
        raw_to_canon, tag_lens, taxonomy = await build_taxonomy(pairs, AsyncLLM(s))
        _write(out / "tag_map_v2.json", raw_to_canon)
        _write(out / "tag_lens_v2.json", tag_lens)
        _write(out / "tag_taxonomy_llm.json", taxonomy)
        print(f"llm: {len(tag_lens)} canonical tags; {USAGE.calls} calls, "
              f"{USAGE.input_tokens:,} in / {USAGE.output_tokens:,} out tokens")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanical", action="store_true")
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()
    if not (a.mechanical or a.llm):
        ap.error("pick --mechanical and/or --llm")
    asyncio.run(main(a))
