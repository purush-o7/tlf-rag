"""search(): one entry point for every retrieval mode, with an optional rerank and a full trace."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from app.core.settings import Settings
from app.integrations.embeddings import Voyage
from app.integrations.llm import AsyncLLM
from app.modules.retrieval.frame import frame as frame_query
from app.modules.retrieval.frame import trim
from app.modules.retrieval.fusion import rrf, top
from app.modules.retrieval.index import CorpusIndex
from app.modules.retrieval.lens_fusion import LensTrace, lens_fusion

MODES = ("tlf", "hybrid", "dense", "bm25")


@dataclass
class Hit:
    row: int
    score: float
    lens: str | None = None
    rerank_score: float | None = None


@dataclass
class SearchResult:
    query: str
    mode: str
    rerank: bool
    hits: list[Hit]
    lenses: list[LensTrace] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


class _Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.s = time.perf_counter()

            def __exit__(self, *_):
                timer.t[name] = round((time.perf_counter() - self.s) * 1000, 1)
        return _Ctx()


class RetrievalService:
    def __init__(self, index: CorpusIndex, voyage: Voyage, llm: AsyncLLM, settings: Settings):
        self.index, self.voyage, self.llm, self.s = index, voyage, llm, settings

    async def _query_vec(self, text: str) -> np.ndarray:
        v = (await self.voyage.embed([text], input_type="query"))[0]
        return v / (float(np.linalg.norm(v)) or 1.0)

    def dense(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.index.unit_mat @ qvec
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.index.bm25.top(query, k)

    async def search(self, query: str, *, mode: str = "tlf", k: int = 10, rerank: bool = False,
                     framing: dict[str, dict] | None = None) -> SearchResult:
        """`framing` may be passed in (e.g. cached by the eval) to skip the LLM call."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        timer = _Timer()
        depth = max(k, self.s.rerank_pool) if rerank else k
        lenses: list[LensTrace] = []

        if mode == "bm25":
            with timer("bm25"):
                ranked = [Hit(i, s) for i, s in self.bm25(query, depth)]
        elif mode == "dense":
            with timer("embed"):
                q = await self._query_vec(query)
            with timer("dense"):
                ranked = [Hit(i, s) for i, s in self.dense(q, depth)]
        elif mode == "hybrid":
            with timer("embed"):
                q = await self._query_vec(query)
            with timer("fuse"):
                pool = max(depth, 50)
                lists = {"dense": [i for i, _ in self.dense(q, pool)],
                         "bm25": [i for i, _ in self.bm25(query, pool)]}
                scores, best = rrf(lists, None, self.s.hybrid_k_rrf)
                ranked = [Hit(d, scores[d], best[d]) for d in top(scores, depth)]
        else:
            if framing is None:
                with timer("frame"):
                    framing = await frame_query(query, self.llm, self.s.frame_effort)
            if not framing:                               # nothing framed: fall back to dense
                return await self.search(query, mode="dense", k=k, rerank=rerank)
            framing = trim(framing, self.s.max_lenses, self.s.min_lens_weight)
            lane = self.s.query_lane > 0
            with timer("embed"):
                names = list(framing)
                texts = [framing[n]["phrase"] for n in names] + ([query] if lane else [])
                vecs = await self.voyage.embed(texts, input_type="query")
                phrase_vecs = dict(zip(names, vecs))
                query_vec = vecs[-1] if lane else None
            with timer("fuse"):
                fused, lenses = lens_fusion(
                    self.index, framing, phrase_vecs, pool=self.s.pool, k_out=depth,
                    k_rrf=self.s.k_rrf, tilt=self.s.tilt, enrich=self.s.enrich,
                    dedup=self.s.dedup, k_tags=self.s.k_tags, query_vec=query_vec,
                    query_lane=self.s.query_lane)
                ranked = [Hit(d, s, lens) for d, s, lens in fused]

        if rerank and ranked:
            with timer("rerank"):
                docs = [self.index.units[h.row].embed_text[:4000] for h in ranked]
                order = await self.voyage.rerank(query, docs, top_k=k)
                ranked = [Hit(ranked[i].row, ranked[i].score, ranked[i].lens, s) for i, s in order]

        return SearchResult(query=query, mode=mode, rerank=rerank, hits=ranked[:k], lenses=lenses,
                            timings_ms=timer.t)
