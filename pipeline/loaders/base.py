"""Loader protocol: a source file → a uniform LoadedDoc (pages + text-layer flags)."""

from __future__ import annotations

from typing import Protocol

from ..models import LoadedDoc


class Loader(Protocol):
    exts: tuple[str, ...]

    def load(self, path: str) -> LoadedDoc:
        ...
