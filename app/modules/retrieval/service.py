"""search(): one entry point for every retrieval mode, with an optional rerank and a full trace.

`map` (the default) is map-guided search: Claude reads the knowledge map and writes 3-5 search questions
in the corpus's vocabulary (`questions.write_questions`); each question retrieves its own list by
hybrid search (dense + BM25, or dense alone with `map_search="dense"`); the lists merge by RRF; the
reranker then orders the merged candidates against the original question.

`tlf` is the earlier blind lens fusion (`lens_fusion`), kept for comparison.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from app.core.settings import Settings
from app.integrations.embeddings import Voyage
from app.integrations.llm import AsyncLLM
from app.modules.retrieval.frame import frame as frame_query
from app.modules.retrieval.fusion import rrf, top
from app.modules.retrieval.index import CorpusIndex
from app.modules.retrieval.lens_fusion import LensTrace, lens_fusion
from app.modules.retrieval.questions import write_questions

MODES = ("map", "tlf", "hybrid", "dense", "bm25")


@dataclass
class Hit:
    row: int
    score: float
    lens: str | None = None          # tlf: the lens that contributed most; map: the question ("q2")
    rerank_score: float | None = None


@dataclass
class SearchResult:
    query: str
    mode: str
    rerank: bool
    hits: list[Hit]
    lenses: list[LensTrace] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)      # map: [{"question", "tags": [(tag, passages)]}]
    timings_ms: dict[str, float] = field(default_factory=dict)
    not_covered: list[str] = field(default_factory=list)     # map: what the knowledge map has no material for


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


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (float(np.linalg.norm(v)) or 1.0)


class RetrievalService:
    def __init__(self, index: CorpusIndex, voyage: Voyage, llm: AsyncLLM, settings: Settings):
        self.index, self.voyage, self.llm, self.s = index, voyage, llm, settings

    async def _query_vec(self, text: str) -> np.ndarray:
        return _unit((await self.voyage.embed([text], input_type="query"))[0])

    def dense(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.index.unit_mat @ qvec
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.index.bm25.top(query, k)

    def hybrid(self, query: str, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Dense and BM25 lists (each at least 50 deep) merged by RRF."""
        pool = max(k, 50)
        lists = {"dense": [i for i, _ in self.dense(qvec, pool)],
                 "bm25": [i for i, _ in self.bm25(query, pool)]}
        scores, _ = rrf(lists, None, self.s.hybrid_k_rrf)
        return [(d, scores[d]) for d in top(scores, k)]

    async def search(self, query: str, *, mode: str = "map", k: int = 10, rerank: bool = False,
                     framing: dict[str, dict] | None = None, plan: dict | None = None) -> SearchResult:
        """`framing` (tlf) or `plan` (map) may be passed in, e.g. cached by the eval, to skip the LLM call."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        timer = _Timer()
        depth = max(k, self.s.rerank_pool) if rerank else k
        lenses: list[LensTrace] = []
        questions: list[dict] = []
        not_covered: list[str] = []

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
                ranked = [Hit(i, s) for i, s in self.hybrid(query, q, depth)]
        elif mode == "map":
            if plan is None:
                with timer("questions"):
                    plan = await write_questions(query, self.index, self.llm, self.s.frame_effort,
                                                 guided=self.s.map_guided, terms=self.s.map_terms)
            not_covered = list(plan.get("not_covered", []))
            if not plan["questions"]:                     # nothing to search for: plain hybrid
                fallback = await self.search(query, mode="hybrid", k=k, rerank=rerank)
                fallback.not_covered = not_covered
                return fallback
            ranked = await self._map_path(plan, depth, timer)
            counts = self.index.map_terms(self.s.map_terms)
            questions = [{"question": q["question"], "tags": [(t, counts.get(t, 0)) for t in q["tags"]]}
                         for q in plan["questions"]]
        else:
            if framing is None:
                with timer("frame"):
                    framing = await frame_query(query, self.llm, self.s.frame_effort)
            if not framing:                               # nothing framed: fall back to dense
                return await self.search(query, mode="dense", k=k, rerank=rerank)
            ranked, lenses = await self._lens_path(framing, depth, timer)

        if rerank and ranked:
            with timer("rerank"):
                docs = [self.index.units[h.row].embed_text[:4000] for h in ranked]
                order = await self.voyage.rerank(query, docs, top_k=k)
                ranked = [Hit(ranked[i].row, ranked[i].score, ranked[i].lens, s) for i, s in order]

        return SearchResult(query=query, mode=mode, rerank=rerank, hits=ranked[:k], lenses=lenses,
                            questions=questions, timings_ms=timer.t, not_covered=not_covered)

    async def _map_path(self, plan: dict, depth: int, timer: _Timer) -> list[Hit]:
        texts = [q["question"] for q in plan["questions"]]
        with timer("embed"):
            vecs = [_unit(v) for v in await self.voyage.embed(texts, input_type="query")]
        with timer("fuse"):
            pool = max(depth, self.s.map_pool)
            lists = {}
            for j, (text, v) in enumerate(zip(texts, vecs), 1):
                found = self.hybrid(text, v, pool) if self.s.map_search == "hybrid" else self.dense(v, pool)
                lists[f"q{j}"] = [i for i, _ in found]
            scores, best = rrf(lists, None, self.s.k_rrf)
            return [Hit(d, scores[d], best[d]) for d in top(scores, depth)]

    async def _lens_path(self, framing: dict[str, dict], depth: int,
                         timer: _Timer) -> tuple[list[Hit], list[LensTrace]]:
        with timer("embed"):
            names = list(framing)
            vecs = await self.voyage.embed([framing[n]["phrase"] for n in names], input_type="query")
            phrase_vecs = dict(zip(names, vecs))
        with timer("fuse"):
            fused, lenses = lens_fusion(
                self.index, framing, phrase_vecs, pool=self.s.pool, k_out=depth,
                k_rrf=self.s.k_rrf, tilt=self.s.tilt, enrich=self.s.enrich,
                dedup=self.s.dedup, k_tags=self.s.k_tags)
        return [Hit(d, s, lens) for d, s, lens in fused], lenses
