# Book corpus schema redesign — first-class columns, clean CRUD

> Decision (2026-07). The book tables were scaffolded for the *old* in-app enrichment pipeline
> (`context_prefix`, `concepts` JSONB). The corpus is now produced **offline** by `books/pipeline/`
> (8,282 tagged concept-units across 28 books). This doc redesigns the three tables so every unit
> field is a **first-class column** (native Postgres types + arrays, one `meta` JSONB only), the
> document → section → chunk hierarchy is clean, and full CRUD on books is straightforward.
>
> Tables are **empty everywhere** (no book ever ingested) → clean rebuild, no data migration.

## Principles

1. **First-class columns, not JSONB.** `tags`, `keywords`, `signals` become native `text[]` arrays
   (GIN-indexed) — filterable with `@>`/`&&`, which is exactly what the v2 tag-resolution retrieval
   needs. `meta` JSONB is the *single* catch-all for provenance / future-proofing.
2. **Clean hierarchy.** `book_documents` (1 per book) → `book_sections` (1 per chapter, optional
   parent) → `book_chunks` (1 per concept-unit). Chunk carries `document_id` (required) +
   `section_id` (nullable) so small-to-big still works and a book with no chapter split still fits.
3. **CRUD by design.** A stable `slug` on the document + a `content_hash` on the chunk make ingest
   **idempotent** (re-run upserts, never duplicates). `ON DELETE CASCADE` means deleting a book
   removes its sections + chunks in one shot. Soft-delete (`deleted_at`) per house convention.
4. **Retrieval-ready.** `embedding` (HNSW cosine) + generated `tsv` (GIN) on every chunk for
   dense + BM25 hybrid; `category` + `tags` indexed for lens/tag filtering.

## `book_documents` — one row per book (28 rows)

| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| **slug** | varchar(120) **unique** | stable key (`nison-2001-japanese-candlestick-…`) — idempotent ingest + CRUD handle |
| title | varchar(500) not null | |
| author | varchar(255) | |
| published_year | int | the "era" tag |
| license | varchar(50) | `public-domain` / `copyrighted` |
| source_kind | varchar(20) | `book` |
| **dimensions** | text[] | coverage lenses this book serves (A–M / category set) — GIN |
| **figures_hint** | varchar(10) | `heavy` / `light` / `none` |
| file_name, mime_type, file_size, storage_path | varchar/int | original source file (optional) |
| status | varchar(20) | `ready` / `processing` / `failed` |
| error | varchar(500) | |
| section_count, chunk_count | int | denormalized counts (kept in sync on ingest) |
| chunking_strategy, embedding_provider, embedding_model | varchar | provenance for reproducibility |
| meta | jsonb | catch-all (raw slug, ingest run id, …) |
| created_at, updated_at, deleted_at | timestamptz | soft delete |

Indexes: `unique(slug)`, `ix(status, deleted_at)`, GIN on `dimensions`.

## `book_sections` — one row per chapter (optional parent context)

| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → book_documents **ON DELETE CASCADE**, not null, indexed | |
| section_index | int not null | ordinal within the book |
| chapter | varchar(150) | chapter label / slug (from `chapters_annotated/NN_title`) |
| title | varchar(500) | |
| page_range | varchar(50) | optional |
| text | text not null | full chapter text — the **small-to-big parent context** |
| unit_count | int | denormalized |
| created_at, updated_at | timestamptz | |

Indexes: `unique(document_id, section_index)`.

## `book_chunks` — one row per concept-unit (8,282 rows)

The retrievable unit. Every dissection field gets a real column.

| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → book_documents **CASCADE**, not null, indexed | |
| section_id | uuid FK → book_sections **CASCADE**, **nullable**, indexed | small-to-big parent |
| unit_index | int not null | ordinal within the book |
| **content_hash** | char(64) not null | sha256 of content — idempotent upsert key |
| title | varchar(500) | |
| **concept** | varchar(200) | canonical concept name (nullable), indexed |
| **category** | varchar(30) | the lens/dimension (nullable), indexed |
| synopsis | text | |
| content | text not null | **what gets embedded** |
| psychology | text | crowd/individual psychology behind it |
| **tags** | text[] | first-class, **GIN** — the tag-resolution + filter surface |
| **keywords_chart** | text[] | chart-side search expansion |
| **keywords_news** | text[] | news/sentiment-side search expansion |
| **signals** | text[] | what to look for to identify/apply it |
| embedding | vector(1024) | voyage-4-large — **HNSW cosine** |
| tsv | tsvector generated | `to_tsvector('english', title ‖ synopsis ‖ content)` — **GIN**, BM25 |
| meta | jsonb | provenance `{source_chapter, passage_index}` + misc |
| created_at, updated_at, deleted_at | timestamptz | soft delete |

Indexes: HNSW on `embedding`, GIN on `tsv`, GIN on `tags`, `unique(document_id, content_hash)`,
`ix(document_id, section_id)`, `ix(category)`, `ix(concept)`.

## What changes in code

- **`app/models/central/book.py`** — rewrite all three models to the above (drop `context_prefix`,
  JSONB `concepts`; add `slug`, `dimensions`, `content_hash`, `category`, `concept`, `psychology`,
  `tags`, `keywords_chart`, `keywords_news`, `signals`; retarget `tsv` to title+synopsis+content).
- **Migration** — one revision: drop the old `book_chunks` (empty) + recreate all three tables at the
  new shape (cleaner than 15 ALTERs). Down-revision recreates the old shape.
- **Retrieval** (`rag/retrieval/base.py` `Hit`, `dense.py`, `sparse.py`) — `Hit` gains `concept`,
  `category`, `tags`, `keywords`; dense/sparse SELECTs read the new columns; `parent_text` still from
  `book_sections.text`.
- **Old in-app pipeline** (`rag/pipeline.py`, `enrichment.py`, `book_service.py`, `routers/books/`) —
  no longer the ingest path for the central corpus. Keep the upload endpoint working (retarget to new
  columns) or mark it admin-only/deprecated; the corpus is loaded by the new Phase-3 loader below.
- **Agent** (`routers/ai/_agent.py`) — `search_books` result shaping updated for the new `Hit`.

## New Phase-3 loader (`books/` JSON → DB)

A dedicated ingest (script or admin endpoint) that:
1. For each book: upsert `book_documents` by `slug` (from `catalog.yaml`).
2. For each `chapters_annotated/NN_*.txt`: upsert `book_sections` (parent text).
3. For each concept-unit in `06_concept_units.json`: compute `content_hash`, embed `content`
   (Voyage, batched 100), upsert `book_chunks` with all first-class fields + `section_id`.
4. Recompute `section_count` / `chunk_count` on the document; set `status=ready`.

Idempotent: re-running re-embeds only new/changed units (hash miss); deleting a book cascades.

## CRUD story (what this buys)

- **Create/refresh a book** — run the loader for its slug; upserts doc + sections + chunks.
- **Delete a book** — soft-delete the document (filter `deleted_at`), or hard-delete → CASCADE removes
  sections + chunks.
- **Update a unit** — re-ingest; `content_hash` change replaces just that chunk.
- **Query** — filter by `category`/`tags` (GIN), dense/BM25 over chunks, join `section_id` for parent
  context, join `document_id` for citation (title/author/era).

## Open (tie to the v2 retrieval brainstorm)

- The **tag-resolution index** (canonical tags embedded) — separate small table `book_tag_index`
  (canonical_tag, lens, embedding) built in Phase 2.5. Not part of this schema change; noted so the
  columns above (`tags`, `category`) are the inputs it clusters from.
