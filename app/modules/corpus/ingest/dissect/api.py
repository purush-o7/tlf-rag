"""Dissect a passage into concept units through the Claude API (the default backend)."""

from __future__ import annotations

import logging

from app.core.exceptions import UpstreamError
from app.integrations.llm import SyncLLM

from .claude_code import _parse_units

logger = logging.getLogger(__name__)


class ApiDissector:
    name = "api"

    def __init__(self, llm: SyncLLM | None = None, *, effort: str = "medium") -> None:
        self.llm = llm or SyncLLM()
        self.effort = effort

    def dissect(self, prompt: str) -> list[dict] | None:
        """Parsed units, [] for a passage with nothing to teach, None on failure (retried next run)."""
        try:
            out = self.llm.text(prompt, effort=self.effort, max_tokens=32000)
        except UpstreamError as exc:
            logger.warning("dissect failed: %s", exc)
            return None
        return _parse_units(out)
