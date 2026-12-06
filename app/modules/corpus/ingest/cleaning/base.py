"""Cleaner protocol: text → normalized text. Cleaners compose in a chain."""

from __future__ import annotations

from typing import Protocol


class Cleaner(Protocol):
    name: str

    def clean(self, text: str) -> str:
        ...
