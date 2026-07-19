"""Describer protocol: (image path, prompt) → verbal description (or None on failure)."""

from __future__ import annotations

from typing import Protocol


class FigureDescriber(Protocol):
    name: str

    def describe(self, image_abs_path: str, prompt: str) -> str | None:
        ...
