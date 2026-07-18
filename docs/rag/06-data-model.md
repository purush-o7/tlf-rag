# Data Model — Additive Schema Changes

> Supporting doc for D1–D4. **Additive only** — extends the existing `knowledge_documents` /
> `knowledge_chunks` tables; nothing existing breaks. Notes vs. books share the same tables,
> distinguished by `source_kind`.

---

## `knowledge_documents` (additions)

| Column | Type | Purpose |
|---|---|---|
| `source_kind` | `str` default `'note'` | `'note'` (today) \| `'book'` |
| `author` | `str \| None` | book author |
| `published_year` | `int \| None` | drives the **era** framing ("1923 advice") |
| `license` | `str \| None` | e.g. `'public-domain'` |

## `knowledge_chunks` (additions)

| Column | Type | Purpose |
|---|---|---|
| `title` | `str \| None` | concept-unit title (D1 Hybrid/LLM) |
| `synopsis` | `str \| None` | one-line summary — powers UI cards + citations (D2 Rich) |
| `concepts` | `jsonb \| None` | tags for faceted filtering (D2 Rich) |
| `context_prefix` | `str \| None` | the Contextual-Retrieval prefix that was embedded (D2) |
| `chapter` | `str \| None` | citation |
| `page_range` | `str \| None` | citation |
| `chunking_strategy` | `str \| None` | which D1 strategy produced this row — **enables A/B coexistence** |

Existing `embedding Vector(1536)` stays. If D4 chooses Voyage, a **separate migration** changes/adds
the vector column (and, for A/B, a scratch `embedding_voyage Vector(1024)` alongside).

## Migrations

- One Alembic migration for the additive columns above (safe, no data change).
- A **second, separate** migration only if/when D4 = Voyage (dimensioned vector column + re-embed job).

## Retrieval result shape (stable across strategies)

```json
{
  "unit_id": "reminiscences::ch4::u2",
  "title": "Sitting tight through a trend",
  "synopsis": "The money is made by sitting, not trading …",
  "concepts": ["patience", "trend-following"],
  "source": "Reminiscences of a Stock Operator",
  "era": 1923,
  "chapter": "4",
  "page_range": "51-53",
  "content": "<chunk text>",
  "score": 0.71
}
```

Every retrieval strategy (Dense/Hybrid/Reranked) returns this shape, so the agent tool and API
don't change when we swap strategies.
