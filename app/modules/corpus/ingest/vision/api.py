"""Describe a rendered page image through the Claude API (the default backend)."""

from __future__ import annotations

import base64
import logging

from app.core.exceptions import UpstreamError
from app.integrations.llm import SyncLLM

from .claude_code import _MIN_DESC

logger = logging.getLogger(__name__)


class ApiDescriber:
    name = "api"

    def __init__(self, llm: SyncLLM | None = None, *, effort: str = "medium") -> None:
        self.llm = llm or SyncLLM()
        self.effort = effort

    def describe(self, image_abs_path: str, prompt: str) -> str | None:
        with open(image_abs_path, "rb") as fh:
            b64 = base64.standard_b64encode(fh.read()).decode()
        try:
            out = self.llm.text(prompt, effort=self.effort, max_tokens=8000, image=("image/png", b64))
        except UpstreamError as exc:
            logger.warning("describe failed: %s", exc)
            return None
        return out if len(out) >= _MIN_DESC else None
