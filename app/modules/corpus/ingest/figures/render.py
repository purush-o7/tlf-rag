"""Render a single PDF page to a PNG (pdftoppm). Works for raster *and* vector charts."""

from __future__ import annotations

import os
import subprocess


def render_page(pdf_path: str, page_index: int, out_png: str, *, dpi: int = 150) -> str | None:
    stem = out_png[:-4] if out_png.lower().endswith(".png") else out_png
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi),
         "-f", str(page_index + 1), "-l", str(page_index + 1), "-singlefile", pdf_path, stem],
        check=False, capture_output=True,
    )
    return out_png if os.path.exists(out_png) else None
