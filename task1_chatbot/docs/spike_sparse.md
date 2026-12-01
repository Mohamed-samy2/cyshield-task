# Spike C: sparse (keyword) search

**Result (2026-12-01):** Qdrant 1.20.2 (local Docker) computes BM25 server-side.

- Collection: sparse vector `bm25` with `modifier: idf`.
- Upsert and query pass `{"text": ..., "model": "qdrant/bm25"}` instead of a vector.
- Test: query "dragon castles" returned only the document "The dragons guarded the ancient castle".

**Decision:** use native BM25. No custom sparse encoder in Python or Rust, so no sparse parity test is needed.
