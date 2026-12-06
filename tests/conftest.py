"""Shared fakes: a deterministic embedder and LLM, and a small in-memory index. No network calls."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from app.core.settings import Settings
from app.modules.corpus.store import Book, Unit
from app.modules.retrieval.bm25 import BM25
from app.modules.retrieval.index import CorpusIndex, bm25_text, normalize_rows
from app.modules.retrieval.service import RetrievalService

DIM = 64


def fake_vec(text: str) -> np.ndarray:
    """Bag of hashed words: texts sharing words get similar vectors."""
    v = np.zeros(DIM, dtype=np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeVoyage:
    def __init__(self):
        self.calls = 0

    async def embed(self, texts, *, input_type="document", log=None):
        self.calls += 1
        return np.stack([fake_vec(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)

    async def rerank(self, query, documents, top_k=None):
        q = fake_vec(query)
        scored = sorted(((i, float(fake_vec(d) @ q)) for i, d in enumerate(documents)),
                        key=lambda x: -x[1])
        return scored[:top_k] if top_k else scored

    async def aclose(self):
        pass


class FakeLLM:
    def __init__(self, framing: dict | None = None, answer: str = "Manias end in panic [1]."):
        self.framing = framing or {"lenses": [
            {"lens": "crowd-psychology", "phrase": "crowd mania euphoria speculation", "weight": 5},
            {"lens": "risk", "phrase": "stop loss position sizing", "weight": 2}]}
        self.answer = answer
        self.calls = 0

    async def json(self, prompt, schema, **_):
        self.calls += 1
        return self.framing

    async def text(self, prompt, **_):
        self.calls += 1
        return self.answer


UNITS = [
    ("mackay", "Tulip Mania", "psychology", "crowd mania euphoria tulip speculation bubble",
     ["mania", "euphoria"]),
    ("mackay", "South Sea Bubble", "psychology", "bubble speculation crowd fraud collapse panic",
     ["bubble", "panic"]),
    ("lebon", "Crowd Contagion", "psychology", "crowd contagion emotion imitation herd",
     ["contagion", "herding"]),
    ("selden", "Cutting Losses", "risk", "stop loss small losses discipline position sizing",
     ["stop-loss", "position-sizing"]),
    ("hamilton", "Dow Theory Primary Trend", "trend-framework", "primary trend averages confirm dow theory",
     ["dow-theory", "primary-trend"]),
    ("wyckoff", "Tape Reading Volume", "volume", "tape reading volume supply demand accumulation",
     ["tape-reading", "accumulation"]),
]

TAG_LENS = {"mania": "crowd-psychology", "euphoria": "crowd-psychology", "bubble": "crowd-psychology",
            "panic": "crowd-psychology", "contagion": "crowd-psychology", "herding": "crowd-psychology",
            "stop-loss": "risk", "position-sizing": "risk", "dow-theory": "trend-framework",
            "primary-trend": "trend-framework", "tape-reading": "volume", "accumulation": "volume"}


def make_index() -> CorpusIndex:
    units = []
    for i, (book, concept, cat, text, tags) in enumerate(UNITS):
        units.append(Unit(id=f"{book}/ch/p000/{i}", book=book, chapter="ch", title=concept,
                          concept=concept, category=cat, synopsis=text, content=text,
                          tags_raw=tags, tags=tags))
    tags = sorted(TAG_LENS)
    books = {b: Book(slug=b, title=b.title(), author="", year=1900, source="", license="public-domain",
                     units=sum(1 for u in units if u.book == b)) for b in {u.book for u in units}}
    return CorpusIndex(units=units, books=books,
                       unit_mat=normalize_rows(np.stack([fake_vec(u.embed_text) for u in units])),
                       tags=tags, tag_lens=[TAG_LENS[t] for t in tags],
                       tag_mat=normalize_rows(np.stack([fake_vec(t.replace("-", " ")) for t in tags])),
                       bm25=BM25([bm25_text(u) for u in units]), vocab_source="test")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, rate_limit_per_minute=0, pool=6, k_tags=3, rerank_pool=6)


@pytest.fixture
def index() -> CorpusIndex:
    return make_index()


@pytest.fixture
def retrieval(index, settings) -> RetrievalService:
    return RetrievalService(index, FakeVoyage(), FakeLLM(), settings)
