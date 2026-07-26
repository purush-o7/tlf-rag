"""Pluggable embedder for the testbed. EMBED_PROVIDER = openai (default, fast) | voyage (prod-faithful).

- openai : text-embedding-3-large (3072-dim), high rate limits → fast iteration.
- voyage : voyage-4-large (1024-dim), the exact production model, but free-tier is 3 RPM (paced).

The retrieval MECHANISM we're testing (lens-framing + tag-resolution vs plain) is model-agnostic, so
OpenAI is fine for iterating; re-run with EMBED_PROVIDER=voyage for a final prod-fidelity check.
Batched + on-disk cache keyed by provider/model/input_type/text; retry on transient errors.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import httpx
import numpy as np

# load testbed/.env
_ENV = Path(__file__).with_name(".env")
if _ENV.exists():
    for line in _ENV.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

PROVIDER = os.environ.get("EMBED_PROVIDER", "openai").lower()
_CACHE = Path(__file__).with_name("cache")
_CACHE.mkdir(exist_ok=True)

if PROVIDER == "voyage":
    MODEL, DIM = "voyage-4-large", 1024
    _BATCH = 128
    # Paid/quota tier limits (voyage-4-large): ~3M TPM, 2000 RPM. Stay safely under both with a
    # rolling-window token+request limiter (env-overridable) instead of a crude fixed sleep.
    _TPM_CAP = float(os.environ.get("VOYAGE_TPM_CAP", "2500000"))
    _RPM_CAP = float(os.environ.get("VOYAGE_RPM_CAP", "1500"))
    _MIN_INTERVAL = 0.0
elif PROVIDER == "local":
    # BAAI/bge-small-en-v1.5 — 384-dim, strong retrieval model, runs locally (no rate limits).
    # bge uses a query-side instruction prefix; passages get none — this mirrors Voyage input_type.
    MODEL, DIM = "BAAI/bge-small-en-v1.5", 384
    _BATCH = 256
    _MIN_INTERVAL = 0.0
    _BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
else:
    MODEL, DIM = "text-embedding-3-large", 3072
    _BATCH = 256
    _MIN_INTERVAL = 0.0

_TPM_CAP = globals().get("_TPM_CAP", 0.0)   # 0 => token limiter disabled (local/openai)
_RPM_CAP = globals().get("_RPM_CAP", 0.0)
_req_log: list[tuple[float, int]] = []       # rolling (timestamp, tokens) over the last 60s

_MODEL_OBJ = [None]


def _local_model():
    if _MODEL_OBJ[0] is None:
        from sentence_transformers import SentenceTransformer
        _MODEL_OBJ[0] = SentenceTransformer(MODEL)
    return _MODEL_OBJ[0]


def _encode_local(texts, input_type):
    pre = _BGE_QUERY_PREFIX if input_type == "query" else ""
    vecs = _local_model().encode([pre + t for t in texts], normalize_embeddings=False,
                                 batch_size=64, show_progress_bar=False)
    return [list(map(float, v)) for v in vecs]

_last = [0.0]


def _est_tokens(texts) -> int:
    # conservative overestimate (~1 token / 3.5 chars) so we throttle before Voyage's meter does
    return max(1, sum(len(t) for t in texts) // 3 + len(texts))


def _pace(est_tokens: int = 0):
    if _MIN_INTERVAL:
        dt = time.time() - _last[0]
        if dt < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - dt)
        _last[0] = time.time()
    if not (_TPM_CAP or _RPM_CAP):
        return
    # rolling-window limiter: wait until this request fits under both TPM and RPM over the last 60s
    while True:
        now = time.time()
        while _req_log and now - _req_log[0][0] >= 60.0:
            _req_log.pop(0)
        tok = sum(n for _, n in _req_log)
        req = len(_req_log)
        if (not _TPM_CAP or tok + est_tokens <= _TPM_CAP) and (not _RPM_CAP or req + 1 <= _RPM_CAP):
            break
        # sleep until the oldest entry ages out of the window
        time.sleep(max(0.2, 60.0 - (now - _req_log[0][0]) + 0.05) if _req_log else 0.5)
    _req_log.append((time.time(), est_tokens))


def _ckey(text: str, input_type: str) -> str:
    return hashlib.sha256(f"{PROVIDER}\x00{MODEL}\x00{input_type}\x00{text}".encode()).hexdigest()


def _post_voyage(texts, input_type):
    r = httpx.post("https://api.voyageai.com/v1/embeddings", timeout=60,
                   headers={"Authorization": f"Bearer {os.environ.get('VOYAGE_API_KEY','')}"},
                   json={"input": texts, "model": MODEL, "input_type": input_type})
    r.raise_for_status()
    return [row["embedding"] for row in sorted(r.json()["data"], key=lambda d: d.get("index", 0))]


def _post_openai(texts, input_type):
    r = httpx.post("https://api.openai.com/v1/embeddings", timeout=60,
                   headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY','')}"},
                   json={"input": texts, "model": MODEL})
    r.raise_for_status()
    return [row["embedding"] for row in sorted(r.json()["data"], key=lambda d: d.get("index", 0))]


def _post(texts, input_type):
    if PROVIDER == "local":
        return _encode_local(texts, input_type)
    fn = _post_voyage if PROVIDER == "voyage" else _post_openai
    est = _est_tokens(texts)
    last = None
    for attempt in range(6):
        _pace(est)
        try:
            return fn(texts, input_type)
        except Exception as e:  # noqa: BLE001
            resp = getattr(e, "response", None)
            body = (resp.text[:300] if resp is not None else str(e)[:300])
            last = f"{resp.status_code if resp is not None else '?'}: {body}"
            is_429 = resp is not None and resp.status_code == 429
            if not is_429:   # a 400 won't fix itself on retry — surface it immediately
                raise RuntimeError(f"{PROVIDER} embed failed [{len(texts)} inputs]: {last}")
            time.sleep(8 + attempt * 6)
    raise RuntimeError(f"{PROVIDER} embed failed: {last}")


def embed(texts: list[str], *, input_type: str = "document", log=lambda *a: None) -> np.ndarray:
    out: list[np.ndarray | None] = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        cf = _CACHE / f"{_ckey(t, input_type)}.npy"
        if cf.exists():
            out[i] = np.load(cf)
        else:
            todo.append(i)
    if todo:
        log(f"embed[{PROVIDER}/{input_type}]: {len(texts)-len(todo)} cached, {len(todo)} to fetch")
    # TOKEN-AWARE batching: a request must stay under Voyage's 320k-tokens-per-request limit AND
    # <= _BATCH strings. With the 24k-char guard a single unit can be ~6k tokens, so a fixed count of
    # 128 could hit ~512k tokens → 400. Pack each batch up to ~_REQ_TOKEN_CAP estimated tokens.
    _REQ_TOKEN_CAP = 90_000   # voyage-4-large hard limit is 120k tokens/request; stay safely under it
                              # (our len//3 estimate can under-count dense numeric/options text)
    done = 0
    i = 0
    while i < len(todo):
        batch = []
        toks = 0
        while i < len(todo) and len(batch) < _BATCH:
            t = (texts[todo[i]] or " ")[:24000]
            est = len(t) // 3 + 1                       # conservative tokens estimate
            if batch and toks + est > _REQ_TOKEN_CAP:   # would overflow — send what we have
                break
            batch.append(todo[i]); toks += est; i += 1
        vecs = _post([(texts[j] or " ")[:24000] for j in batch], input_type)
        for j, v in zip(batch, vecs):
            arr = np.asarray(v, dtype=np.float32)
            np.save(_CACHE / f"{_ckey(texts[j], input_type)}.npy", arr)
            out[j] = arr
        done += len(batch)
        log(f"  {done}/{len(todo)}")
    return np.vstack([o for o in out])


def normalize(m):
    n = np.linalg.norm(m, axis=1, keepdims=True); n[n == 0] = 1.0
    return m / n


def cosine_topk(query, matrix_norm, k):
    q = query / (np.linalg.norm(query) or 1.0)
    sims = matrix_norm @ q
    idx = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in idx]
