"""Voyage AI: embeddings (voyage-4-large, 1024-dim) and reranking (rerank-2.5).

Embeddings are cached on disk, one `.npy` per text, keyed by sha256(provider, model, input_type,
text). The key matches the original testbed's cache, so vectors computed there are reused as-is.
Batches are packed by an estimated token budget to stay under Voyage's per-request limit.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path

import httpx
import numpy as np

from app.core.exceptions import UpstreamError
from app.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

_URL = "https://api.voyageai.com/v1"
_BATCH = 128
_REQ_TOKEN_CAP = 90_000        # Voyage's limit is 120k tokens/request; chars//3 can under-count
_MAX_CHARS = 24_000


def cache_key(text: str, input_type: str, model: str) -> str:
    return hashlib.sha256(f"voyage\x00{model}\x00{input_type}\x00{text}".encode()).hexdigest()


class Voyage:
    def __init__(self, settings: Settings | None = None, client: httpx.AsyncClient | None = None):
        self.s = settings or get_settings()
        self.cache = self.s.cache_dir / "embeddings"
        self.cache.mkdir(parents=True, exist_ok=True)
        self._client = client

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _post(self, path: str, body: dict) -> dict:
        if not self.s.voyage_api_key:
            raise UpstreamError("VOYAGE_API_KEY is not set")
        headers = {"Authorization": f"Bearer {self.s.voyage_api_key}"}
        last = ""
        for attempt in range(6):
            try:
                r = await self._http().post(f"{_URL}/{path}", json=body, headers=headers)
            except httpx.HTTPError as exc:
                last = str(exc)
                await asyncio.sleep(2 + attempt * 2)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                last = f"{r.status_code}: {r.text[:200]}"
                await asyncio.sleep(4 + attempt * 4)
                continue
            if r.status_code >= 400:
                raise UpstreamError(f"Voyage {path} failed {r.status_code}: {r.text[:200]}")
            return r.json()
        raise UpstreamError(f"Voyage {path} failed after retries: {last}")

    def _path(self, text: str, input_type: str) -> Path:
        return self.cache / f"{cache_key(text, input_type, self.s.embed_model)}.npy"

    def cached(self, text: str, input_type: str) -> np.ndarray | None:
        p = self._path(text, input_type)
        return np.load(p) if p.exists() else None

    async def embed(self, texts: list[str], *, input_type: str = "document",
                    log=lambda *_: None) -> np.ndarray:
        out: list[np.ndarray | None] = [self.cached(t, input_type) for t in texts]
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            log(f"embed[{input_type}]: {len(texts) - len(todo)} cached, {len(todo)} to fetch")
        i = 0
        while i < len(todo):
            batch, toks = [], 0
            while i < len(todo) and len(batch) < _BATCH:
                est = len((texts[todo[i]] or " ")[:_MAX_CHARS]) // 3 + 1
                if batch and toks + est > _REQ_TOKEN_CAP:
                    break
                batch.append(todo[i])
                toks += est
                i += 1
            data = await self._post("embeddings", {
                "input": [(texts[j] or " ")[:_MAX_CHARS] for j in batch],
                "model": self.s.embed_model, "input_type": input_type})
            rows = sorted(data["data"], key=lambda d: d.get("index", 0))
            for j, row in zip(batch, rows):
                v = np.asarray(row["embedding"], dtype=np.float32)
                np.save(self._path(texts[j], input_type), v)
                out[j] = v
            log(f"  {i}/{len(todo)}")
        if not texts:
            return np.zeros((0, self.s.embed_dim), dtype=np.float32)
        return np.vstack(out)

    async def rerank(self, query: str, documents: list[str], top_k: int | None = None) -> list[tuple[int, float]]:
        """Returns (document index, relevance score), best first."""
        if not documents:
            return []
        body = {"query": query, "documents": documents, "model": self.s.rerank_model}
        if top_k:
            body["top_k"] = top_k
        data = await self._post("rerank", body)
        return [(int(d["index"]), float(d["relevance_score"])) for d in data["data"]]
