"""Remove archive.org digitization boilerplate from OCR'd scans.

Deliberately conservative: it strips known boilerplate lines only. Aggressive OCR *character*
correction is left to the LLM dissection stage — a global find/replace ("tine"→"the") would corrupt
legitimate words.
"""

from __future__ import annotations

import re

_BOILERPLATE = [
    re.compile(r"Digitized by .{0,40}Internet Archive.*", re.I),
    re.compile(r"in \d{4}\s+with funding from.*", re.I),
    re.compile(r"https?://\S*archive\.org/\S+", re.I),
    re.compile(r"^\s*Google\s*$", re.I | re.M),
]


class ArchiveOcrCleaner:
    name = "archive_ocr"

    def clean(self, text: str) -> str:
        for pat in _BOILERPLATE:
            text = pat.sub("", text)
        return text
