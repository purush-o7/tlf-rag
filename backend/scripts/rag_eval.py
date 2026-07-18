"""Retrieval eval CLI — score the book RAG on a gold set.

Usage (from be_manthan/):
    # 1. Propose a gold set from an ingested book (review the JSON, then trust it):
    .venv/bin/python -m scripts.rag_eval propose <book_document_id> --n 30 --out gold.json

    # 2. Score current config against a gold set:
    .venv/bin/python -m scripts.rag_eval run --gold gold.json --k 5

Change strategy/provider via the DB config store (/admin/config) or env, then re-run to A/B.
Metrics: recall@k, MRR, top-1-on-topic (docs/rag/05-eval-harness.md).
"""

from __future__ import annotations

import argparse
import asyncio
import uuid

from app.core.db_engine import db_manager
from app.services.rag.eval import evaluate, load_goldset, save_goldset
from app.services.rag.eval.goldset import propose_goldset


async def _run(args) -> None:
    await db_manager.initialize()
    try:
        if args.cmd == "propose":
            pairs = await propose_goldset(uuid.UUID(args.document_id), n=args.n)
            save_goldset(pairs, args.out)
            print(f"Proposed {len(pairs)} gold pairs → {args.out} (review before trusting)")
            return
        gold = load_goldset(args.gold)
        m = await evaluate(gold, k=args.k)
        print(f"\nGold pairs: {m.n}   (k={args.k})")
        print(f"  recall@{args.k}    : {m.recall_at_k:.3f}")
        print(f"  MRR           : {m.mrr:.3f}")
        print(f"  top-1 on-topic: {m.top1_on_topic:.3f}")
        if m.misses:
            print(f"  misses ({len(m.misses)}):")
            for q in m.misses[:20]:
                print(f"    - {q}")
    finally:
        await db_manager.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Book RAG retrieval eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("propose", help="LLM-propose a gold set from an ingested book")
    pr.add_argument("document_id")
    pr.add_argument("--n", type=int, default=30)
    pr.add_argument("--out", default="gold.json")
    rn = sub.add_parser("run", help="score a gold set against current config")
    rn.add_argument("--gold", required=True)
    rn.add_argument("--k", type=int, default=5)
    asyncio.run(_run(p.parse_args()))


if __name__ == "__main__":
    main()
