"""Situation → per-lens framing via `claude -p` (subscription). The AI picks the RELEVANT lenses
and describes the situation through each — this is the v2 [1] FRAME step."""

from __future__ import annotations

import json
import re
import subprocess

from lenses import LENSES


def build_prompt(situation: str) -> str:
    lens_block = "\n".join(f"- {k}: {v}" for k, v in LENSES.items())
    return (
        "You are analysing a live market situation for a trading-knowledge retrieval system.\n"
        f"SITUATION:\n\"\"\"\n{situation}\n\"\"\"\n\n"
        "Below are analysis LENSES. Pick ONLY the lenses relevant to this situation (skip the rest). "
        "For each chosen lens give:\n"
        "  - phrase: a short phrase (5-15 words) describing the situation THROUGH that lens, using the "
        "vocabulary a trading book would use.\n"
        "  - weight: an integer 1-5 for how CENTRAL this lens is to the situation — 5 = the crux / what "
        "the situation is fundamentally about, 3 = clearly relevant, 1 = minor supporting angle. Be "
        "discriminating: usually only ONE or TWO lenses deserve a 5.\n\n"
        f"LENSES:\n{lens_block}\n\n"
        'Output ONLY a JSON object mapping each relevant lens to {"phrase": "...", "weight": N}, e.g. '
        '{"options": {"phrase": "...", "weight": 5}, "risk": {"phrase": "...", "weight": 2}}. '
        "No prose, no markdown."
    )


def frame(situation: str, *, model: str = "claude-sonnet-5", timeout: int = 120) -> dict:
    """Returns {lens: {"phrase": str, "weight": int 1-5}} for the lenses the AI judged relevant."""
    prompt = build_prompt(situation)
    prompt = "".join(ch for ch in prompt if ch in "\n\t" or ord(ch) >= 32)
    try:
        res = subprocess.run(
            ["claude", "-p", prompt, "--permission-mode", "bypassPermissions", "--model", model],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {}
    out = (res.stdout or "").strip()
    if out.startswith("```"):
        out = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", out).strip()
    try:
        d = json.loads(out)
    except Exception:
        m = re.search(r"\{.*\}", out, re.S)
        d = json.loads(m.group(0)) if m else {}
    framing = {}
    for k, v in (d or {}).items():
        if k not in LENSES:
            continue
        if isinstance(v, dict):                       # new shape {phrase, weight}
            phrase = v.get("phrase")
            try:
                w = int(v.get("weight", 3))
            except (TypeError, ValueError):
                w = 3
        elif isinstance(v, str):                      # tolerate old shape (phrase only)
            phrase, w = v, 3
        else:
            continue
        if isinstance(phrase, str) and phrase.strip():
            framing[k] = {"phrase": phrase.strip(), "weight": max(1, min(5, w))}
    return framing
