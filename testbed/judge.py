"""LLM judge — scores one scenario's retrieval via `claude -p`. Returns relevance 0-5, which expected
concepts were covered vs missing, and a one-line note. The corpus-gap vs retrieval-gap verdict is
decided downstream (evaluate.py) by checking whether each 'missing' concept actually exists in the corpus."""

from __future__ import annotations

import json
import re
import subprocess


def _claude_json(prompt: str, model: str, timeout: int) -> dict:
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
        return json.loads(out)
    except Exception:
        m = re.search(r"\{.*\}", out, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except Exception:
            return {}


def build_prompt(situation: str, expect: str, units: list[tuple[str, str, str]]) -> str:
    block = "\n".join(f"- [{lens}] {title}: {syn[:160]}" for lens, title, syn in units)
    return (
        "You are evaluating a trading-knowledge RETRIEVAL system. Given a market SITUATION and the "
        "concept-units it retrieved, judge how well the set covers what a knowledgeable trader/analyst "
        "would want to read for this situation.\n\n"
        f"SITUATION:\n\"\"\"\n{situation}\n\"\"\"\n\n"
        f"REFERENCE (concepts an expert flagged as ideal for this situation): {expect}\n\n"
        f"RETRIEVED UNITS:\n{block}\n\n"
        "Judge independently (the reference is only a hint). Output ONLY JSON:\n"
        '{"relevance": <0-5 int>, "covered": ["<concept>", ...], "missing": ["<concept>", ...], '
        '"note": "<one sentence>"}\n'
        "- relevance: 0 = irrelevant, 3 = usable, 5 = excellent on-target coverage.\n"
        "- covered: key concepts the retrieval got RIGHT (short names).\n"
        "- missing: important concepts that a good answer needs but are ABSENT from the retrieved set. "
        "Give each as a SHORT 1-3 word canonical name only — no parentheticals, no qualifiers, no "
        "explanations (good: 'max pain', 'IV crush', 'contango'; bad: 'spinning top (vs doji)'). "
        "[] if nothing missing.\n"
        "No prose, no markdown."
    )


def judge(situation: str, expect: str, units: list[tuple[str, str, str]],
          *, model: str = "claude-sonnet-5", timeout: int = 120) -> dict:
    d = _claude_json(build_prompt(situation, expect, units), model, timeout)
    if not isinstance(d, dict):
        return {}
    try:
        rel = int(d.get("relevance"))
    except (TypeError, ValueError):
        rel = None
    return {
        "relevance": rel,
        "covered": [str(x) for x in d.get("covered", []) if isinstance(x, str)],
        "missing": [str(x) for x in d.get("missing", []) if isinstance(x, str)],
        "note": str(d.get("note", "")),
    }
