"""Dissect a passage into concept-units via Claude Code headless (`claude -p`), returning parsed JSON.

Reuses the vision layer's session-limit / error handling: a limit message raises SessionLimitError
(caller stops + resumes later); other errors / unparseable output return None (retried next run).
"""

from __future__ import annotations

import json
import re
import subprocess
import time

from ..vision.claude_code import _ERROR, _LIMIT, SessionLimitError

_ARRAY = re.compile(r"\[.*\]", re.S)


def _parse_units(out: str) -> list[dict] | None:
    out = out.strip()
    if out.startswith("```"):                       # strip a ```json … ``` fence if present
        out = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", out).strip()
    try:
        data = json.loads(out)
    except Exception:  # noqa: BLE001 — try to salvage the array from surrounding prose
        m = _ARRAY.search(out)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return None
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None
    return [u for u in data if isinstance(u, dict)]


class ClaudeCodeDissector:
    name = "claude-code"

    def __init__(self, *, model: str | None = "claude-sonnet-5", timeout: int = 400,
                 retries: int = 3) -> None:
        self.model = model
        self.timeout = timeout
        self.retries = retries

    def dissect(self, prompt: str) -> list[dict] | None:
        """Dissect with retry+backoff on transient throttles. A session-limit still raises (stop);
        an empty [] is a VALID result (non-trading passage) and returned as-is, not retried."""
        # PDF text can carry NUL / other control bytes; a NUL in a subprocess arg raises ValueError
        # ("embedded null byte"). Strip them so a bad passage can't crash the whole run.
        prompt = "".join(ch for ch in prompt if ch in "\n\t" or ord(ch) >= 32)
        cmd = ["claude", "-p", prompt, "--permission-mode", "bypassPermissions"]
        if self.model:
            cmd += ["--model", self.model]
        for attempt in range(self.retries):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
                out = (res.stdout or "").strip()
            except (subprocess.TimeoutExpired, ValueError, OSError):
                out, res = "", None
            if out and _LIMIT.search(out[:300]):
                raise SessionLimitError(out[:120])
            ok = res is not None and res.returncode == 0 and len(out) >= 2 \
                and not _ERROR.search(out[:200])
            units = _parse_units(out) if ok else None
            if units is not None:                      # includes a valid empty [] → cache it
                return units
            if attempt < self.retries - 1:
                time.sleep(6 + attempt * 6)            # 6s, 12s backoff on throttle/parse-fail
        return None
