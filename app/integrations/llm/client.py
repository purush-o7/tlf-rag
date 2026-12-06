"""Claude API client: structured JSON calls and plain-text calls, async (server) and sync (offline jobs).

Every call goes through the Messages API with adaptive thinking (the model default) and an explicit
effort. With `llm_fallbacks` on, a request the primary model declines is re-run server-side on a
fallback model (beta `server-side-fallback-2026-07-01`, `fallbacks: "default"`).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import anthropic

from app.core.exceptions import UpstreamError
from app.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

_FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Usage:
    """Running token totals, so scripts can report what a run cost."""
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    by_model: dict[str, int] = field(default_factory=dict)

    def add(self, response) -> None:
        u = response.usage
        self.input_tokens += (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) \
            + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        self.output_tokens += u.output_tokens or 0
        self.calls += 1
        self.by_model[response.model] = self.by_model.get(response.model, 0) + 1


USAGE = Usage()


def _params(s: Settings, *, prompt, system, effort, max_tokens, schema, image=None,
            cache_system: bool = False) -> dict:
    content: list[dict] | str = prompt
    if image is not None:
        media_type, b64 = image
        content = [{"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                   {"type": "text", "text": prompt}]
    output_config: dict = {"effort": effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    p: dict = {"model": s.llm_model, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": content}], "output_config": output_config}
    if system:
        # a long, stable system prompt (e.g. the knowledge map) is cached so repeat calls read it
        p["system"] = ([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
                       if cache_system else system)
    if s.llm_fallbacks:
        p["betas"] = [_FALLBACK_BETA]
        p["fallbacks"] = "default"
    return p


def _text(response) -> str:
    if response.stop_reason == "refusal":
        cat = getattr(getattr(response, "stop_details", None), "category", None)
        raise UpstreamError(f"The model declined this request ({cat or 'no category'})")
    if response.stop_reason == "max_tokens":
        logger.warning("response hit max_tokens; output may be truncated")
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text").strip()


def _json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise UpstreamError(f"Model returned invalid JSON: {exc}") from exc


def _wrap(exc: Exception) -> UpstreamError:
    if isinstance(exc, anthropic.AuthenticationError):
        return UpstreamError("Claude API authentication failed: check ANTHROPIC_API_KEY")
    if isinstance(exc, anthropic.RateLimitError):
        return UpstreamError("Claude API rate limit reached; try again shortly")
    if isinstance(exc, anthropic.APIStatusError):
        return UpstreamError(f"Claude API error {exc.status_code}: {exc.message}")
    if isinstance(exc, anthropic.APIConnectionError):
        return UpstreamError("Could not reach the Claude API")
    return UpstreamError(str(exc))


class AsyncLLM:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._client = anthropic.AsyncAnthropic(api_key=self.s.anthropic_api_key or None)

    async def _create(self, **p):
        try:
            if "betas" in p:
                r = await self._client.beta.messages.create(**p)
            else:
                r = await self._client.messages.create(**p)
        except anthropic.APIError as exc:
            raise _wrap(exc) from exc
        USAGE.add(r)
        return r

    async def json(self, prompt: str, schema: dict, *, system: str | None = None,
                   effort: str = "low", max_tokens: int = 8000, cache_system: bool = False) -> dict:
        r = await self._create(**_params(self.s, prompt=prompt, system=system, effort=effort,
                                         max_tokens=max_tokens, schema=schema,
                                         cache_system=cache_system))
        return _json(_text(r))

    async def text(self, prompt: str, *, system: str | None = None, effort: str = "medium",
                   max_tokens: int = 16000) -> str:
        r = await self._create(**_params(self.s, prompt=prompt, system=system, effort=effort,
                                         max_tokens=max_tokens, schema=None))
        return _text(r)


class SyncLLM:
    """For offline, thread-pooled jobs (ingestion: dissect, figure description)."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._client = anthropic.Anthropic(api_key=self.s.anthropic_api_key or None)

    def _create(self, **p):
        try:
            if "betas" in p:
                r = self._client.beta.messages.create(**p)
            else:
                r = self._client.messages.create(**p)
        except anthropic.APIError as exc:
            raise _wrap(exc) from exc
        USAGE.add(r)
        return r

    def json(self, prompt: str, schema: dict, *, effort: str = "medium", max_tokens: int = 16000) -> dict:
        r = self._create(**_params(self.s, prompt=prompt, system=None, effort=effort,
                                   max_tokens=max_tokens, schema=schema))
        return _json(_text(r))

    def text(self, prompt: str, *, effort: str = "medium", max_tokens: int = 16000,
             image: tuple[str, str] | None = None) -> str:
        r = self._create(**_params(self.s, prompt=prompt, system=None, effort=effort,
                                   max_tokens=max_tokens, schema=None, image=image))
        return _text(r)
