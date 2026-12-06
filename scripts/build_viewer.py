"""Rebuild docs/eval_viewer.html from the cached multi-facet eval (no API calls beyond a cached index).

    python -m scripts.build_viewer
"""

from __future__ import annotations

import asyncio
import json

from app.core.settings import ROOT, get_settings
from app.integrations.embeddings import Voyage
from app.modules.eval.viewer import write_viewer
from app.modules.retrieval.index import build_index


async def main() -> None:
    s = get_settings()
    voyage = Voyage(s)
    try:
        index = await build_index(s, voyage, log=print)
        out = s.data_dir / "eval"
        results = json.loads((out / "results.json").read_text()).get("multifacet") \
            if (out / "results.json").exists() else None
        print(f"wrote {write_viewer(index, out / 'multifacet', ROOT / 'docs' / 'eval_viewer.html', results)}")
    finally:
        await voyage.aclose()


if __name__ == "__main__":
    asyncio.run(main())
