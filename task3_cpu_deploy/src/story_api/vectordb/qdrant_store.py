"""Qdrant implementation. Collection layout is built by task1's ingestion notebook:
one point per chunk, vectors `dense` and `bm25`, payload story_id/title/title_norm/genre/
chunk_idx/text."""

from typing import Any

from qdrant_client import AsyncQdrantClient, models

from .base import Chunk, normalize
from .embedder import Embedder

BM25_MODEL = "qdrant/bm25"
CANDIDATES = 100  # per search method, before rank fusion
SCROLL_LIMIT = 2_000  # more than any story's chunk count and than the number of stories


def _chunk(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        story_id=payload["story_id"],
        title=payload["title"],
        genre=payload["genre"],
        chunk_idx=payload["chunk_idx"],
        text=payload["text"],
    )


def _filter(**conditions: Any) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in conditions.items()
        ]
    )


class QdrantStore:
    def __init__(self, url: str, collection: str, embedder: Embedder) -> None:
        # cloud_inference=True: Qdrant computes the BM25 vector from raw text.
        self._client = AsyncQdrantClient(url=url, cloud_inference=True, timeout=60)
        self._collection = collection
        self._embedder = embedder

    async def _scroll(self, **conditions: Any) -> list[Chunk]:
        points, _ = await self._client.scroll(
            self._collection,
            scroll_filter=_filter(**conditions),
            limit=SCROLL_LIMIT,
            with_payload=True,
        )
        return [_chunk(p.payload or {}) for p in points]

    async def story(self, story_id: int) -> list[Chunk]:
        return sorted(await self._scroll(story_id=story_id), key=lambda c: c.chunk_idx)

    async def by_title(self, title: str) -> list[Chunk]:
        found = await self._scroll(title_norm=normalize(title), chunk_idx=0)
        return sorted(found, key=lambda c: c.story_id)

    async def titles(self) -> list[str]:
        return sorted({normalize(c.title) for c in await self._scroll(chunk_idx=0)})

    async def by_genre(self, genre: str) -> list[Chunk]:
        found = await self._scroll(genre=genre, chunk_idx=0)
        return sorted(found, key=lambda c: (c.title, c.story_id))

    async def search(self, query: str, limit: int) -> list[Chunk]:
        dense = await self._embedder.embed_query(query)
        keywords = models.Document(text=query, model=BM25_MODEL)
        response = await self._client.query_points(
            self._collection,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=CANDIDATES),
                models.Prefetch(query=keywords, using="bm25", limit=CANDIDATES),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [_chunk(p.payload or {}) for p in response.points]

    async def close(self) -> None:
        await self._client.close()
