"""Format-agnostic normalization applied to every book (last in the chain)."""

from __future__ import annotations

import re


class CommonCleaner:
    name = "common"

    def clean(self, text: str) -> str:
        text = text.replace("\x0c", "\n")                    # form feeds → newlines
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"(\w)[-­]\n(\w)", r"\1\2", text)  # de-hyphenate across line breaks
        text = re.sub(r"[ \t]+", " ", text)                   # collapse intra-line whitespace
        text = re.sub(r" *\n *", "\n", text)                  # trim around newlines
        text = re.sub(r"\n{3,}", "\n\n", text)                # cap blank runs at one
        return text.strip()
