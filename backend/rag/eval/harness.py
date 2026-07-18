"""Run a gold set through ``search_books`` and score it: recall@k, MRR, top-1-on-topic.

Every strategy/provider choice (D1–D4) becomes a measured A/B: change the config, re-run, compare.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.services.rag.eval.goldset import GoldPair
from app.services.rag.retrieval.base import Hit
from app.services.rag.retrieval import search_books


@dataclass
class Metrics:
    n: int
    recall_at_k: float      # fraction of queries whose expected unit is in the top-k
    mrr: float              # mean reciprocal rank of the first correct hit
    top1_on_topic: float    # fraction where the #1 hit is the expected one
    misses: list[str]       # queries with no correct hit in top-k


def _matches(g: GoldPair, h: Hit) -> bool:
    if g.expected_unit_id and h.unit_id == g.expected_unit_id:
        return True
    if g.expected_substring and g.expected_substring.lower() in h.content.lower():
        return True
    return False


async def evaluate(gold: list[GoldPair], *, k: int = 5) -> Metrics:
    if not gold:
        return Metrics(0, 0.0, 0.0, 0.0, [])
    recall = rr = top1 = 0.0
    misses: list[str] = []
    for g in gold:
        hits = await search_books(g.query, k=k)
        ranks = [i for i, h in enumerate(hits) if _matches(g, h)]
        if ranks:
            recall += 1
            rr += 1 / (ranks[0] + 1)
            if ranks[0] == 0:
                top1 += 1
        else:
            misses.append(g.query)
    n = len(gold)
    return Metrics(
        n=n, recall_at_k=round(recall / n, 4), mrr=round(rr / n, 4),
        top1_on_topic=round(top1 / n, 4), misses=misses)
