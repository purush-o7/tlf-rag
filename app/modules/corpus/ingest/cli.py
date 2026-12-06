"""CLI for the ingestion pipeline (offline; writes data/processed/<slug>/).

    python -m app.modules.corpus.ingest.cli list                         # catalog overview
    python -m app.modules.corpus.ingest.cli run [--all|--book SLUG]      # extract, clean, chapters
    python -m app.modules.corpus.ingest.cli figures --book SLUG [--all-pages] [--merge]
    python -m app.modules.corpus.ingest.cli dissect [--book SLUG,...]    # chapters -> concept units
    python -m app.modules.corpus.ingest.cli status

`figures` and `dissect` call Claude through the API by default (`--backend api`); `--backend
claude-code` runs them through the `claude -p` CLI instead, as the original pipeline did.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .catalog import PROCESSED_DIR, load_catalog
from .orchestrator import BookPipeline


def _cmd_list(_args) -> None:
    books = load_catalog()
    print(f"{len(books)} books in catalog\n")
    print(f"{'SLUG':52} {'FMT':5} {'LICENSE':13} {'FIG':6} DIMENSIONS")
    print("-" * 100)
    for b in books:
        print(f"{b.slug[:52]:52} {b.fmt:5} {b.license:13} {b.figures:6} {','.join(b.dimensions)}")


def _cmd_run(args) -> None:
    books = load_catalog()
    if args.book:
        books = [b for b in books if b.slug == args.book]
        if not books:
            sys.exit(f"no book with slug {args.book!r}")
    pipe = BookPipeline()
    print(f"{'BOOK':48} {'DETECTOR':10} {'CH':>4} {'OCR':>4}  NOTES")
    print("-" * 96)
    for b in books:
        try:
            m = pipe.run(b, force=args.force)
        except Exception as exc:  # noqa: BLE001
            print(f"{b.slug[:48]:48} {'ERROR':10}   -    -   {exc}")
            continue
        if m.get("skipped"):
            print(f"{b.slug[:48]:48} {'(cached)':10}   -    -")
            continue
        note = f"{m['clean_chars']:,} chars"
        if m.get("scanned"):
            note += " [scanned→OCR]"
        print(f"{b.slug[:48]:48} {m['detector']:10} {m['chapters']:>4} {m['ocr_pages']:>4}  {note}")


def _describer(args):
    if args.backend == "claude-code":
        from .vision.claude_code import ClaudeCodeDescriber
        if not ClaudeCodeDescriber.available():
            sys.exit("`claude` CLI not found; use --backend api")
        return ClaudeCodeDescriber(model=args.model)
    from .vision.api import ApiDescriber
    return ApiDescriber()


def _dissector(args):
    if args.backend == "claude-code":
        from .dissect.claude_code import ClaudeCodeDissector
        return ClaudeCodeDissector(model=args.model)
    from .dissect.api import ApiDissector
    return ApiDissector()


def _cmd_figures(args) -> None:
    from .vision.describe import describe_book
    from .vision.merge import merge_book

    books = load_catalog()
    if args.book:
        books = [b for b in books if b.slug == args.book]
        if not books:
            sys.exit(f"no book with slug {args.book!r}")
    elif args.heavy:
        books = [b for b in books if b.figures in ("heavy", "light", "all") and b.fmt == "pdf"]
    else:
        sys.exit("specify --book SLUG or --heavy")

    describer = _describer(args)
    for b in books:
        print(f"\n=== {b.slug} (figures={b.figures}) ===")
        res = describe_book(b, describer=describer, limit=args.limit, workers=args.workers,
                            dpi=args.dpi, all_pages=args.all_pages)
        if args.merge:
            merge_book(b)
        if res.get("limit_hit"):
            print("\n⚠ Session limit reached — stopping. Re-run the same command after it resets; "
                  "already-described pages are cached and skipped.")
            break


def _cmd_figindex(_args) -> None:
    from .figures.index import build_corpus_index
    s = build_corpus_index()
    print(f"{'BOOK':52} {'DET':>4} {'DONE':>4} {'PEND':>4} {'CHARTS':>6}  {'STATUS'}")
    print("-" * 90)
    for b in s["books"]:
        st = "complete" if b["complete"] else ("pending" if b["described"] == 0 else "partial")
        print(f"{b['slug'][:52]:52} {b['detected']:>4} {b['described']:>4} {b['pending']:>4} "
              f"{b['charts']:>6}  {st}")
    t = s["totals"]
    print("-" * 90)
    print(f"{'TOTALS':52} {t['detected']:>4} {t['described']:>4} {t['pending']:>4} {t['charts']:>6}")
    print("\nwrote data/processed/<slug>/figures/index.json and data/processed/figures_index.json")


def _cmd_dissect(args) -> None:
    import glob

    from .dissect.run import dissect_book

    def _done_total() -> int:
        return len(glob.glob(os.path.join(PROCESSED_DIR, "*", "units", "*.json")))

    books = load_catalog()
    if args.book:
        wanted = [s.strip() for s in args.book.split(",") if s.strip()]
        by_slug = {b.slug: b for b in books}
        missing = [s for s in wanted if s not in by_slug]
        if missing:
            sys.exit(f"unknown slug(s): {missing}")
        books = [by_slug[s] for s in wanted]          # preserve the requested (priority) order
    dissector = _dissector(args)
    for b in books:
        per_book = args.limit
        if args.total:                                  # global cap across the corpus
            done = _done_total()
            if done >= args.total:
                print(f"\n✓ reached total cap ({args.total} passages, {done} done) — "
                      "stopping. Run again later (without --total or a higher one) for the rest.")
                break
            per_book = min(per_book or 10**9, args.total - done)
        print(f"\n=== {b.slug} ===")
        res = dissect_book(b, dissector=dissector, limit=per_book, workers=args.workers)
        if res.get("limit_hit"):
            print("\n⚠ Session limit — stopping. Re-run the same command after it resets "
                  "(cached passages are skipped).")
            break


def _cmd_status(_args) -> None:
    for slug in sorted(os.listdir(PROCESSED_DIR)) if os.path.isdir(PROCESSED_DIR) else []:
        mf = os.path.join(PROCESSED_DIR, slug, "manifest.json")
        if not os.path.exists(mf):
            continue
        m = json.load(open(mf))
        print(f"{slug[:48]:48} detector={m['detector']:9} chapters={m['chapters']:>3} "
              f"clean={m['clean_chars']:>9,}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="app.modules.corpus.ingest.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=_cmd_list)
    r = sub.add_parser("run")
    r.add_argument("--all", action="store_true")
    r.add_argument("--book", help="run a single book by slug")
    r.add_argument("--force", action="store_true", help="re-run even if cached")
    r.set_defaults(func=_cmd_run)
    f = sub.add_parser("figures", help="Phase 1.5: render figure pages → verbal descriptions")
    f.add_argument("--book", help="a single book slug")
    f.add_argument("--heavy", action="store_true", help="all figure-bearing PDF books")
    f.add_argument("--all-pages", action="store_true",
                   help="describe EVERY page (diagram/slide-centric books w/ unlabeled vector charts)")
    f.add_argument("--limit", type=int, help="max NEW pages to describe this run (sampling)")
    f.add_argument("--workers", type=int, default=3, help="concurrent vision calls")
    f.add_argument("--dpi", type=int, default=150)
    f.add_argument("--backend", choices=["api", "claude-code"], default="api")
    f.add_argument("--model", help="model for --backend claude-code (api uses LLM_MODEL)")
    f.add_argument("--merge", action="store_true", help="also merge into chapters_annotated/")
    f.set_defaults(func=_cmd_figures)

    sub.add_parser("figindex", help="rebuild per-book figures/index.json + corpus roll-up") \
        .set_defaults(func=_cmd_figindex)

    d = sub.add_parser("dissect", help="Phase 2: chapters → tagged concept-units")
    d.add_argument("--book", help="comma-separated book slugs in priority order (omit to run all)")
    d.add_argument("--limit", type=int, help="max NEW passages per book this run")
    d.add_argument("--total", type=int, help="global cap: stop once this many passages are done corpus-wide")
    d.add_argument("--workers", type=int, default=3)
    d.add_argument("--backend", choices=["api", "claude-code"], default="api")
    d.add_argument("--model", default="claude-sonnet-5",
                   help="model for --backend claude-code (api uses LLM_MODEL)")
    d.set_defaults(func=_cmd_dissect)

    sub.add_parser("status").set_defaults(func=_cmd_status)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
