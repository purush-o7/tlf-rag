"""Tesseract OCR for image-only PDF pages — the rasterize-then-recognize flow.

Same method proven on Natenberg: ``pdftoppm`` renders a page to PNG, ``tesseract`` reads it. We drive
it per page (``-f/-l/-singlefile``) so we only rasterize what we need. Requires the poppler + tesseract
CLIs on PATH (checked by ``available()``).
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile


def available() -> bool:
    return bool(shutil.which("pdftoppm") and shutil.which("tesseract"))


def ocr_pdf_pages(pdf_path: str, page_indices: list[int], *, dpi: int = 200, lang: str = "eng") -> dict[int, str]:
    """Return {page_index: ocr_text} for the given 0-based page indices."""
    out: dict[int, str] = {}
    if not page_indices or not available():
        return out
    with tempfile.TemporaryDirectory() as td:
        for idx in page_indices:
            stem = os.path.join(td, "p")
            subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi), "-f", str(idx + 1), "-l", str(idx + 1),
                 "-singlefile", pdf_path, stem],
                check=False, capture_output=True,
            )
            pngs = glob.glob(stem + "*.png")
            if not pngs:
                continue
            res = subprocess.run(
                ["tesseract", pngs[0], "stdout", "-l", lang],
                check=False, capture_output=True, text=True,
            )
            out[idx] = res.stdout or ""
            for p in pngs:
                try:
                    os.remove(p)
                except OSError:
                    pass
    return out
