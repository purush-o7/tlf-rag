"""Strip the Project Gutenberg license header/footer, keeping only the work itself."""

from __future__ import annotations

import re

_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)


class GutenbergCleaner:
    name = "gutenberg"

    def clean(self, text: str) -> str:
        m = _START.search(text)
        if m:
            text = text[m.end():]
        m = _END.search(text)
        if m:
            text = text[:m.start()]
        return text
