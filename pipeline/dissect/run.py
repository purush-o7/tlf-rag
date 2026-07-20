"""Phase-2 orchestrator — dissect a book's chapters into tagged concept-units.

Reads chapters_annotated/ (chart-enriched) when present, else chapters/. Windows each chapter into
passages, dissects each via Claude Code, and caches one JSON per passage (resume-safe). Parallel,
stop-on-limit. Aggregates all units into processed/<slug>/06_concept_units.json.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..catalog import PROCESSED_DIR
from ..vision.claude_code import SessionLimitError
from .claude_code import ClaudeCodeDissector
from .passages import split_passages
from .prompt import build_prompt


def _source_dir(bdir: str) -> str | None:
    for name in ("chapters_annotated", "chapters"):
        d = os.path.join(bdir, name)
        if os.path.isdir(d) and os.listdir(d):
            return d
    return None


def _passage_tasks(src_dir: str) -> list[tuple[str, int, str]]:
    tasks = []
    for fn in sorted(os.listdir(src_dir)):
        if not fn.endswith(".txt"):
            continue
        text = open(os.path.join(src_dir, fn), encoding="utf-8").read()
        stem = fn[:-4]
        for i, passage in enumerate(split_passages(text)):
            tasks.append((stem, i, passage))
    return tasks


def _dissect_one(book, stem, i, passage, outdir, dissector) -> tuple[str, str]:
    units = dissector.dissect(build_prompt(
        passage, book_title=book.title, author=book.author or "", era=book.year or ""))
    if units is None:
        return ("fail", f"{stem}#{i}")
    rec = {"book": book.slug, "chapter": stem, "passage": i, "units": units}
    with open(os.path.join(outdir, f"{stem}__p{i:03d}.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2)
    return ("ok", f"{stem}#{i}: {len(units)} units")


def dissect_book(book, *, dissector=None, limit: int | None = None, workers: int = 3,
                 processed_dir: str = PROCESSED_DIR, log=print) -> dict:
    bdir = os.path.join(processed_dir, book.slug)
    src = _source_dir(bdir)
    if not src:
        log(f"{book.slug}: no chapters — run Phase 1 first")
        return {"slug": book.slug, "skipped": True}

    dissector = dissector or ClaudeCodeDissector()
    outdir = os.path.join(bdir, "units")
    os.makedirs(outdir, exist_ok=True)

    tasks = _passage_tasks(src)
    pending = [t for t in tasks
               if not os.path.exists(os.path.join(outdir, f"{t[0]}__p{t[1]:03d}.json"))]
    if limit is not None:
        pending = pending[:limit]

    done, limit_hit = 0, False
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_dissect_one, book, s, i, p, outdir, dissector): (s, i)
                for (s, i, p) in pending}
        for fut in as_completed(futs):
            try:
                status, note = fut.result()
            except SessionLimitError as exc:
                limit_hit = True
                log(f"  ⚠ SESSION LIMIT ({exc}) — stopping. Resume after it resets.")
                for f in futs:
                    f.cancel()
                break
            except Exception as exc:  # noqa: BLE001 — a bad passage must not kill the whole batch
                log(f"  passage error (skipped): {exc}")
                continue
            log(f"  {note}" if status == "ok" else f"  {note}: fail")
            if status == "ok":
                done += 1

    total = _aggregate(book, outdir, bdir, src)
    src_name = os.path.basename(src)
    log(f"{book.slug}: {len(tasks)} passages [{src_name}] · {total} units (+{done} passages this run)")
    return {"slug": book.slug, "passages": len(tasks), "units": total,
            "new": done, "limit_hit": limit_hit}


def _aggregate(book, outdir: str, bdir: str, src: str) -> int:
    units = []
    for fn in sorted(os.listdir(outdir)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(outdir, fn), encoding="utf-8"))
        for u in rec.get("units", []):
            u = dict(u)
            u["_source"] = {"book": book.slug, "chapter": rec["chapter"], "passage": rec["passage"]}
            units.append(u)
    with open(os.path.join(bdir, "06_concept_units.json"), "w", encoding="utf-8") as fh:
        json.dump({"book": book.slug, "source": os.path.basename(src),
                   "unit_count": len(units), "units": units}, fh, ensure_ascii=False, indent=2)
    return len(units)
