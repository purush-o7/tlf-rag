"""Split a chapter into size-bounded passages on paragraph boundaries.

Chapters vary from ~10 KB (Selden) to 100 KB+ (Bulkowski). We window them so each dissection call
has a bounded input/output and stays high-quality; the Phase-2.5 catalog step merges concepts that
span passages, so a split mid-concept is harmless.
"""

from __future__ import annotations

import re

_PARA = re.compile(r"\n\s*\n")


def split_passages(text: str, *, target: int = 12000, hard_max: int = 15000) -> list[str]:
    paras = _PARA.split(text)
    passages: list[str] = []
    buf = ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if buf and len(buf) + len(p) + 2 > target:
            passages.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
        while len(buf) > hard_max:                 # a single oversized block → hard split
            passages.append(buf[:hard_max])
            buf = buf[hard_max:].lstrip()
    if buf.strip():
        passages.append(buf.strip())
    return passages
