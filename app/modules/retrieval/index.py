"""The in-memory corpus index: units, their vectors, the tag vectors with lenses, and BM25.

Built once at startup. Vectors come from `data/index/` when it matches the current units and tags;
otherwise from the per-text embedding cache, calling Voyage only for texts not cached yet.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.settings import Settings
from app.integrations.embeddings import Voyage
from app.modules.corpus.store import Book, Unit, load_books, load_units
from app.modules.retrieval.bm25 import BM25
from app.modules.tags import vocab as vocab_mod
from app.modules.tags.lenses import LENSES
from app.modules.tags.topics import load_topics

logger = logging.getLogger(__name__)


def normalize_rows(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


def unit_ids_key(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


@dataclass
class CorpusIndex:
    units: list[Unit]
    books: dict[str, Book]
    unit_mat: np.ndarray            # (n_units, dim), L2-normalised
    tags: list[str]
    tag_lens: list[str]
    tag_mat: np.ndarray             # (n_tags, dim), L2-normalised
    bm25: BM25
    vocab_source: str = ""
    by_id: dict[str, int] = field(default_factory=dict)
    tag_pos: dict[str, int] = field(default_factory=dict)
    lens_rows: dict[str, np.ndarray] = field(default_factory=dict)
    tag_units: dict[str, list[int]] = field(default_factory=dict)    # canonical tag -> unit rows
    topics: dict[str, dict] = field(default_factory=dict)            # topic -> {"lens", "tags"}
    topic_units: dict[str, list[int]] = field(default_factory=dict)  # topic -> unit rows

    def __post_init__(self):
        self.by_id = {u.id: i for i, u in enumerate(self.units)}
        self.tag_pos = {t: i for i, t in enumerate(self.tags)}
        lens_rows: dict[str, list[int]] = {}
        for i, lens in enumerate(self.tag_lens):
            lens_rows.setdefault(lens, []).append(i)
        self.lens_rows = {k: np.array(v, dtype=np.int64) for k, v in lens_rows.items()}
        self.tag_units = {t: [] for t in self.tags}
        for row, u in enumerate(self.units):
            for t in dict.fromkeys(u.tags):
                if t in self.tag_units:
                    self.tag_units[t].append(row)
        self.topic_units = {name: [] for name in self.topics}
        for name, topic in self.topics.items():
            wanted = set(topic["tags"])
            self.topic_units[name] = [row for row, u in enumerate(self.units) if wanted & set(u.tags)]
        self._knowledge_maps: dict[str, str] = {}

    def effective_map(self, kind: str) -> str:
        """The map actually used: "topics" only when asked for and topics exist, else "tags"."""
        return "topics" if kind == "topics" and self.topics else "tags"

    def map_terms(self, kind: str = "tags") -> dict[str, int]:
        """Every term of the map (tag or topic) with its passage count."""
        if self.effective_map(kind) == "topics":
            return {name: len(rows) for name, rows in self.topic_units.items()}
        return {t: len(self.tag_units[t]) for t in self.tags}

    def knowledge_map(self, kind: str = "tags") -> str:
        """Every lens with its hint and every term in it (canonical tags, or topics), most-used first,
        with passage counts.

        `map` mode sends it to Claude so its search questions aim at what the corpus actually holds.
        """
        kind = self.effective_map(kind)
        if kind not in self._knowledge_maps:
            counts = self.map_terms(kind)
            if kind == "topics":
                lens_of = {name: t["lens"] for name, t in self.topics.items()}
                terms = list(self.topics)
            else:
                lens_of = dict(zip(self.tags, self.tag_lens))
                terms = self.tags
            blocks = []
            for lens, hint in LENSES.items():
                mine = sorted((t for t in terms if lens_of[t] == lens), key=lambda t: (-counts[t], t))
                listed = ", ".join(f"{t} ({counts[t]})" for t in mine) or "(no material)"
                blocks.append(f"### {lens}: {hint}\n{listed}")
            self._knowledge_maps[kind] = "\n\n".join(blocks)
        return self._knowledge_maps[kind]

    def resolve_tags(self, qvec: np.ndarray, lens: str, k: int) -> list[tuple[str, float]]:
        """Nearest canonical tags to a query vector, among the tags of one lens."""
        rows = self.lens_rows.get(lens)
        if rows is None or not len(rows):
            return []
        sims = self.tag_mat[rows] @ qvec
        order = np.argsort(-sims)[:k]
        return [(self.tags[rows[o]], float(sims[o])) for o in order]


def bm25_text(u: Unit) -> str:
    return " ".join([u.title, u.concept, u.synopsis, u.content, " ".join(u.tags)])


def _load_saved(index_dir: Path, ids_key: str, tags: list[str], model: str):
    meta_f = index_dir / "meta.json"
    if not meta_f.exists():
        return None
    meta = json.loads(meta_f.read_text())
    if meta.get("units_key") != ids_key or meta.get("tags") != tags or meta.get("model") != model:
        return None
    return np.load(index_dir / "units.npy"), np.load(index_dir / "tags.npy")


def save(index: CorpusIndex, settings: Settings, unit_mat: np.ndarray, tag_mat: np.ndarray) -> None:
    d = settings.index_dir
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "units.npy", unit_mat.astype(np.float32))
    np.save(d / "tags.npy", tag_mat.astype(np.float32))
    (d / "meta.json").write_text(json.dumps({
        "model": settings.embed_model, "units_key": unit_ids_key([u.id for u in index.units]),
        "n_units": len(index.units), "tags": index.tags}, indent=0))


async def build_index(settings: Settings, voyage: Voyage, *, log=logger.info,
                      persist: bool = True) -> CorpusIndex:
    units = load_units(settings.data_dir)
    books = load_books(settings.data_dir, units)
    vocab = vocab_mod.load_vocabulary(settings.data_dir)
    vocab_mod.apply(vocab, units)
    tags, tag_lens = vocab_mod.tag_index(vocab, units, settings.min_tag_freq)
    log(f"corpus: {len(units)} units, {len(books)} books, {len(tags)} tags (vocab={vocab.source})")

    ids_key = unit_ids_key([u.id for u in units])
    saved = _load_saved(settings.index_dir, ids_key, tags, settings.embed_model)
    if saved is not None:
        unit_mat, tag_mat = saved
        log("vectors: loaded from data/index")
    else:
        unit_mat = await voyage.embed([u.embed_text for u in units], input_type="document", log=log)
        tag_mat = await voyage.embed(tags, input_type="document", log=log)

    index = CorpusIndex(units=units, books=books, unit_mat=normalize_rows(unit_mat), tags=tags,
                        tag_lens=tag_lens, tag_mat=normalize_rows(tag_mat),
                        bm25=BM25([bm25_text(u) for u in units]), vocab_source=vocab.source,
                        topics=load_topics(settings.data_dir))
    if saved is None and persist:
        save(index, settings, unit_mat, tag_mat)
    return index
