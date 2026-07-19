"""Describe an image with Claude Code headless (`claude -p`) — uses the user's subscription, no API key.

`claude -p "<prompt referencing an image path>" --permission-mode bypassPermissions` reads the image
via Claude Code's Read tool and returns the description on stdout.

Robustness (learned the hard way): when the subscription session/usage limit is hit, `claude -p`
prints an error like "You've hit your session limit · resets 1:20pm" to stdout and exits — if that
were cached as a "description" the whole corpus fills with garbage. So we:
  - raise SessionLimitError on a limit message (the caller stops the run; resume after it resets);
  - return None on any other error / non-zero exit / too-short output (not cached ⇒ retried later).
"""

from __future__ import annotations

import re
import shutil
import subprocess

_LIMIT = re.compile(
    r"(hit your session limit|·\s*resets|\bsession limit\b|\busage limit\b|"
    r"reached your usage limit|out of .* credits)", re.I)
_ERROR = re.compile(
    r"(\brate limit\b|please try again later|api error|overloaded|execution error|"
    r"credit balance|invalid api key|authentication)", re.I)
_MIN_DESC = 60   # a real description is 5-9 sentences; anything shorter is an error/noise


class SessionLimitError(RuntimeError):
    """Raised when `claude -p` reports the subscription limit — caller should stop and resume later."""


class ClaudeCodeDescriber:
    name = "claude-code"

    def __init__(self, *, model: str | None = None, timeout: int = 300) -> None:
        self.model = model
        self.timeout = timeout

    @staticmethod
    def available() -> bool:
        return bool(shutil.which("claude"))

    def describe(self, image_abs_path: str, prompt: str) -> str | None:
        cmd = ["claude", "-p", prompt, "--permission-mode", "bypassPermissions"]
        if self.model:
            cmd += ["--model", self.model]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return None
        out = (res.stdout or "").strip()
        if _LIMIT.search(out[:300]):
            raise SessionLimitError(out[:120])
        if res.returncode != 0 or len(out) < _MIN_DESC or _ERROR.search(out[:200]):
            return None
        return out
