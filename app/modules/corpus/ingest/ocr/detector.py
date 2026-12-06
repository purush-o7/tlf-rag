"""Decide what needs OCR.

Two questions:
- ``pages_needing_ocr`` — which pages have no text layer (image-only).
- ``is_scanned`` — is the *whole book* a scan (most pages missing text)? Phase 1 only OCRs fully
  scanned books; scattered image pages inside a text PDF are figures, handled by the Phase 1.5
  vision track (OCR-ing them as "text" would just yield garbled chart labels).
"""

from __future__ import annotations

from ..models import LoadedDoc


def pages_needing_ocr(doc: LoadedDoc) -> list[int]:
    return doc.needs_ocr_pages


def is_scanned(doc: LoadedDoc, threshold: float = 0.5) -> bool:
    if not doc.pages:
        return False
    missing = sum(1 for p in doc.pages if not p.has_text_layer)
    return missing / len(doc.pages) >= threshold
