"""Retrieval over the in-memory corpus index.

Modes: `bm25` (keyword), `dense` (Voyage embeddings), `hybrid` (dense + BM25 fused with RRF) and
`tlf` (Tag-guided Lens Fusion: frame the query per lens with Claude, resolve each lens phrase to
canonical tags, enrich the phrase vector with them, retrieve per lens, fuse with weighted RRF).
Any mode can be followed by a Voyage rerank.
"""
