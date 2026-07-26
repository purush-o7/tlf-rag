"""External knowledge feeder — loads the offline corpus into the prod ``knowledge`` schema.

This is the ONE-TIME (idempotent, clean-rebuild) bridge from the testbed corpus to the backend:
it reuses ``testbed.store.build()`` (units + cached voyage-4-large embeddings + the canonical tag
taxonomy, all in memory) and writes:

    knowledge.lens_defs     — the 15 lenses
    knowledge.tag_vocab     — each canonical concept: lens + 1024-dim embedding (query enrichment)
    knowledge.tag_map       — raw-tag → canonical (tag_map_v2)
    knowledge.book_documents / book_sections / book_chunks  — the corpus + per-unit embeddings

The backend NEVER runs this; it only reads the result (docs/rag/13). Run:

    python -m feeder.load_knowledge            # full clean rebuild
    python -m feeder.load_knowledge --dry-run  # build + report, touch nothing
    KNOWLEDGE_DB_DSN='postgresql://user:pw@host:5432/db' python -m feeder.load_knowledge

DSN defaults to the local docker Postgres, reading the password from ../be_manthan/.env.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values

HERE = Path(__file__).resolve().parent
BOOKS = HERE.parent                       # …/books
sys.path.insert(0, str(BOOKS))
sys.path.insert(0, str(BOOKS / "testbed"))  # testbed modules use flat imports (embedder, store, …)

from store import build                    # noqa: E402  (testbed/store.py)
from lenses import LENSES                   # noqa: E402  (testbed/lenses.py)

try:
    from pipeline.catalog import load_catalog  # noqa: E402
except Exception:  # pragma: no cover
    load_catalog = None

EMBED_PROVIDER = os.environ.get("EMBED_PROVIDER", "voyage")
EMBED_MODEL = os.environ.get("VOYAGE_MODEL", "voyage-4-large")
KNOWLEDGE_TABLES = (  # truncated + rebuilt (global corpus; NOT the tenant knowledge_* tables)
    "knowledge.book_chunks", "knowledge.book_sections", "knowledge.book_documents",
    "knowledge.tag_vocab", "knowledge.tag_map", "knowledge.lens_defs",
)


def _dsn() -> str:
    if os.environ.get("KNOWLEDGE_DB_DSN"):
        return os.environ["KNOWLEDGE_DB_DSN"]
    env = BOOKS.parent / "be_manthan" / ".env"
    cfg = {}
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, _, v = line.partition("=")
                cfg[k.strip()] = v.strip()
    host = cfg.get("CENTRAL_DB_HOST", "127.0.0.1")
    port = cfg.get("CENTRAL_DB_PORT", "5433")
    name = cfg.get("CENTRAL_DB_NAME", "manthan_central")
    user = cfg.get("CENTRAL_DB_USER", "connectwa")
    pw = cfg.get("CENTRAL_DB_PASSWORD", "")
    return f"postgresql://{user}:{pw}@{host}:{port}/{name}"


def _vec(v) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _book_meta():
    meta = {}
    if load_catalog:
        for b in load_catalog():
            meta[b.slug] = dict(title=b.title, author=b.author, year=b.year, license=b.license)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print(f"[feeder] building corpus (provider={EMBED_PROVIDER}, model={EMBED_MODEL}) …")
    store = build()
    units, U = store.units, store.unit_mat
    tags, tag_lens, T = store.tags, store.tag_lens, store.tag_mat
    canon_lens = {t: L for t, L in zip(tags, tag_lens)}
    print(f"[feeder] {len(units)} units, {len(tags)} canonical tags, dim={U.shape[1]}")

    # per-unit dominant lens (majority lens across the unit's canonical tags)
    def unit_lens(u):
        ls = [canon_lens.get(t) for t in (u.get("tags") or []) if canon_lens.get(t)]
        return Counter(ls).most_common(1)[0][0] if ls else None

    # tag frequency across the corpus
    freq = Counter()
    for u in units:
        for t in (u.get("tags") or []):
            if t in canon_lens:
                freq[t] += 1

    tag_map_v2 = json.loads((BOOKS / "testbed" / "tag_map_v2.json").read_text())
    meta = _book_meta()

    # group units by book (store.load_units carries the slug on ``_book``; chapter is not retained,
    # so book_sections are skipped — retrieval falls back parent_text→content on null section_id).
    by_book = defaultdict(list)
    for i, u in enumerate(units):
        by_book[u.get("_book") or "unknown"].append(i)

    if args.dry_run:
        print(f"[feeder] DRY-RUN: {len(by_book)} books, {len(units)} chunks, {len(tags)} tag_vocab, "
              f"{len(tag_map_v2)} tag_map, {len(LENSES)} lenses. Nothing written.")
        sample = units[0]
        print(f"[feeder] sample chunk lens={unit_lens(sample)} tags={ (sample.get('tags') or [])[:5] }")
        return

    conn = psycopg2.connect(_dsn())
    conn.autocommit = False
    cur = conn.cursor()
    try:
        print("[feeder] truncating knowledge corpus tables (clean rebuild) …")
        cur.execute(f"TRUNCATE {', '.join(KNOWLEDGE_TABLES)} RESTART IDENTITY CASCADE")

        # lens_defs
        execute_values(cur,
            "INSERT INTO knowledge.lens_defs (id, slug, name, description, tag_count, created_at, updated_at) VALUES %s",
            [(str(uuid.uuid4()), slug, slug.replace("-", " ").title(), desc,
              sum(1 for L in tag_lens if L == slug)) for slug, desc in LENSES.items()],
            template="(%s,%s,%s,%s,%s,now(),now())")

        # tag_vocab (canonical + lens + embedding)
        execute_values(cur,
            "INSERT INTO knowledge.tag_vocab (id, canonical, lens, freq, embedding, created_at, updated_at) VALUES %s",
            [(str(uuid.uuid4()), tags[j], tag_lens[j], int(freq.get(tags[j], 0)), _vec(T[j]))
             for j in range(len(tags))],
            template="(%s,%s,%s,%s,%s::vector,now(),now())", page_size=500)

        # tag_map (raw -> canonical); dedupe raw
        seen = set()
        rows = []
        for raw, canon in tag_map_v2.items():
            r = raw.lower().strip()
            if r and r not in seen:
                seen.add(r); rows.append((str(uuid.uuid4()), r, canon))
        execute_values(cur,
            "INSERT INTO knowledge.tag_map (id, raw, canonical, created_at, updated_at) VALUES %s",
            rows, template="(%s,%s,%s,now(),now())", page_size=1000)

        # documents + chunks (no sections — chapter not retained by the store)
        doc_rows, chunk_rows = [], []
        for slug, idxs in by_book.items():
            doc_id = str(uuid.uuid4())
            m = meta.get(slug, {})
            doc_rows.append((doc_id, m.get("title") or slug, m.get("author") or "", m.get("year"),
                             m.get("license") or "public-domain", 0, len(idxs)))
            for local_idx, i in enumerate(idxs):
                u = units[i]
                kw = u.get("keywords") or {}
                chunk_rows.append((
                    str(uuid.uuid4()), doc_id, None, local_idx,
                    (u.get("title") or "")[:500], (u.get("concept") or "")[:500],
                    (u.get("category") or "")[:50], unit_lens(u),
                    u.get("synopsis"), u.get("psychology"), u.get("content") or "",
                    u.get("tags") or [], u.get("signals") or [],
                    kw.get("chart") or [], kw.get("news") or [], _vec(U[i]),
                ))

        execute_values(cur,
            "INSERT INTO knowledge.book_documents "
            "(id, title, author, published_year, license, source_kind, status, section_count, chunk_count, "
            " chunking_strategy, embedding_provider, embedding_model, created_at, updated_at) VALUES %s",
            doc_rows,
            template="(%s,%s,%s,%s,%s,'book','ready',%s,%s,'concept-unit',"
                     f"'{EMBED_PROVIDER}','{EMBED_MODEL}',now(),now())", page_size=200)

        execute_values(cur,
            "INSERT INTO knowledge.book_chunks "
            "(id, document_id, section_id, unit_index, title, concept, category, lens, synopsis, psychology, "
            " content, tags, signals, keywords_chart, keywords_news, embedding, created_at, updated_at) VALUES %s",
            chunk_rows,
            template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,now(),now())", page_size=300)

        conn.commit()
        print(f"[feeder] DONE: {len(doc_rows)} documents, {len(chunk_rows)} chunks, "
              f"{len(tags)} tag_vocab, {len(rows)} tag_map, {len(LENSES)} lenses.")
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close(); conn.close()


if __name__ == "__main__":
    main()
