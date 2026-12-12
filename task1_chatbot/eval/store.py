"""Qdrant: creating the collection, writing chunks and searching them. Reranking or a
different fusion belongs in `Store.rank`."""

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from chunking import embedding_text, normalize
from config import BM25_MODEL, COLLECTION, QDRANT_URL, RERANK_CANDIDATES, UPSERT_BATCH

# Chunks each search method contributes before the two lists are fused.
CANDIDATES = 100
# More than the number of chunks in any story, and than the number of stories.
SCROLL_LIMIT = 2_000
MODES = ("dense", "bm25", "hybrid")
RERANK_MODE = "hybrid+rerank"


@dataclass(frozen=True)
class Chunk:
    story_id: int
    title: str
    genre: str
    chunk_idx: int
    text: str

    @classmethod
    def from_payload(cls, payload: dict) -> "Chunk":
        return cls(**{name: payload[name] for name in cls.__dataclass_fields__})


def _match(key: str, value) -> models.FieldCondition:
    kind = models.MatchAny(any=value) if isinstance(value, list) else models.MatchValue(value=value)
    return models.FieldCondition(key=key, match=kind)


def point_id(story_id: int, chunk_idx: int) -> str:
    """Stable id, so loading the same chunk twice overwrites it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{story_id}:{chunk_idx}"))


class Store:
    def __init__(
        self, embedder, url: str = QDRANT_URL, collection: str = COLLECTION, reranker=None
    ) -> None:
        # cloud_inference=True sends BM25 text to the server, which computes the vector.
        self._client = QdrantClient(url=url, cloud_inference=True, timeout=120)
        self._embedder = embedder
        self._collection = collection
        self._reranker = reranker

    @property
    def modes(self) -> tuple[str, ...]:
        """The search modes this store can run."""
        return (*MODES, RERANK_MODE) if self._reranker else MODES

    # ---- writing ----

    def recreate(self, dim: int) -> None:
        """Deletes the collection if it exists and creates an empty one."""
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            self._collection,
            vectors_config={
                "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field, schema in (
            ("story_id", models.PayloadSchemaType.INTEGER),
            ("title_norm", models.PayloadSchemaType.KEYWORD),
            ("genre", models.PayloadSchemaType.KEYWORD),
            ("chunk_idx", models.PayloadSchemaType.INTEGER),
        ):
            self._client.create_payload_index(self._collection, field, schema)

    def upsert(self, rows: list[dict], batch_size: int = UPSERT_BATCH, progress=None) -> None:
        """Embeds and writes the chunks (payload dicts from `chunking.build_chunks`)."""
        texts = [embedding_text(r) for r in rows]
        average_words = sum(len(t.split()) for t in texts) / len(texts)
        batches = range(0, len(rows), batch_size)
        for start in progress(batches) if progress else batches:
            batch, batch_texts = rows[start : start + batch_size], texts[start : start + batch_size]
            dense = self._embedder.embed_passages(batch_texts)
            self._client.upsert(
                self._collection,
                points=[
                    models.PointStruct(
                        id=point_id(r["story_id"], r["chunk_idx"]),
                        vector={
                            "dense": vector.tolist(),
                            "bm25": models.Document(
                                text=text, model=BM25_MODEL, options={"avg_len": average_words}
                            ),
                        },
                        payload=r,
                    )
                    for r, text, vector in zip(batch, batch_texts, dense, strict=True)
                ],
                wait=True,
            )

    def count(self) -> tuple[int, int]:
        """(chunks, stories) stored."""
        chunks = self._client.count(self._collection, exact=True).count
        stories = self._client.facet(self._collection, "story_id", limit=100_000, exact=True)
        return chunks, len(stories.hits)

    # ---- reading ----

    def _scroll(self, **conditions) -> list[Chunk]:
        points, _ = self._client.scroll(
            self._collection,
            scroll_filter=models.Filter(must=[_match(k, v) for k, v in conditions.items()]),
            limit=SCROLL_LIMIT,
            with_payload=True,
        )
        return [Chunk.from_payload(p.payload) for p in points]

    def catalog(self) -> list[Chunk]:
        """First chunk of every story: titles and genres."""
        return self._scroll(chunk_idx=0)

    def story(self, story_id: int) -> list[Chunk]:
        """All chunks of a story in order; empty if the id does not exist."""
        return sorted(self._scroll(story_id=story_id), key=lambda c: c.chunk_idx)

    def by_title(self, title: str) -> list[Chunk]:
        found = self._scroll(title_norm=normalize(title), chunk_idx=0)
        return sorted(found, key=lambda c: c.story_id)

    def by_genre(self, genre: str) -> list[Chunk]:
        found = self._scroll(genre=genre, chunk_idx=0)
        return sorted(found, key=lambda c: (c.title, c.story_id))

    def index_info(self) -> dict:
        """Size of the collection. Qdrant does not report bytes, so the dense part is
        estimated from the vector count and width (float32). Sparse BM25 vectors and
        the payload are not included."""
        info = self._client.get_collection(self._collection)
        dense = info.config.params.vectors["dense"]
        points = info.points_count or 0
        return {
            "index_points": points,
            "index_dense_dim": dense.size,
            "index_dense_mb": round(points * dense.size * 4 / 1e6, 2),
        }

    def rank(self, query: str, limit: int, mode: str = "hybrid") -> list[Chunk]:
        """The top `limit` chunks. `hybrid` fuses the dense and BM25 ranks (RRF);
        `hybrid+rerank` reorders the best RERANK_CANDIDATES of those with the reranker."""
        if mode == RERANK_MODE and self._reranker:
            found = self.rank(query, max(limit, RERANK_CANDIDATES), "hybrid")
            head = self._reranker.rerank(query, found[:RERANK_CANDIDATES])
            return (head + found[RERANK_CANDIDATES:])[:limit]
        if mode not in MODES:
            raise ValueError(f"unknown search mode: {mode}")
        dense = None if mode == "bm25" else self._embedder.embed_query(query).tolist()
        keywords = models.Document(text=query, model=BM25_MODEL)
        if mode == "hybrid":
            args = {
                "prefetch": [
                    models.Prefetch(query=dense, using="dense", limit=CANDIDATES),
                    models.Prefetch(query=keywords, using="bm25", limit=CANDIDATES),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        else:
            args = {"query": dense if mode == "dense" else keywords, "using": mode}
        points = self._client.query_points(
            self._collection, limit=limit, with_payload=True, **args
        ).points
        return [Chunk.from_payload(p.payload) for p in points]
