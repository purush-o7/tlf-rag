"""In-memory sliding-window rate limit per client IP, for endpoints that spend API credits.

One process, no Redis: enough for a single-instance demo. Behind a proxy, set the real client IP
with uvicorn's --proxy-headers so `request.client.host` is not the proxy's address.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from fastapi import HTTPException, Request

_hits: dict[str, deque[float]] = defaultdict(deque)


def rate_limit(name: str):
    """Limit from `app.state.settings.rate_limit_per_minute`; 0 turns it off."""

    async def _dep(request: Request) -> None:
        limit = request.app.state.settings.rate_limit_per_minute
        if limit <= 0:
            return
        key = f"{name}:{request.client.host if request.client else 'unknown'}"
        now = time.monotonic()
        q = _hits[key]
        while q and now - q[0] >= 60.0:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(status_code=429, detail=f"Rate limit: {limit} requests per minute")
        q.append(now)

    return _dep


def reset() -> None:
    _hits.clear()
