"""Qdrant implementation. The collection is built by task1's `eval/upsert.py`: one point per
chunk, vectors `dense` and `bm25`, payload story_id/title/title_norm/genre/chunk_idx/
section/text.

`search` is the same as task1's `eval/store.py`: hybrid dense + BM25 (RRF), rerank the best
10, keep the top `limit`, and widen the first 3 with their neighbouring chunks."""

from dataclasses import replace
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from .base import Chunk, join_chunks, normalize
from .embedder import Embedder
from .reranker import Reranker

BM25_MODEL = "qdrant/bm25"
CANDIDATES = 15  # per search method, before rank fusion
RERANK_CANDIDATES = 8
EXPAND_TOP = 1  # this many hits also get their previous and next chunk
EXPAND_WINDOW = 1
SCROLL_LIMIT = 2_000  # more than any story's chunk count and than the number of stories


def _chunk(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        story_id=payload["story_id"],
        title=payload["title"],
        genre=payload["genre"],
        chunk_idx=payload["chunk_idx"],
        text=payload["text"],
        section=payload.get("section", ""),
    )


def _passage(chunk: Chunk) -> str:
    """The text the reranker scores: the same text task1 embeds and indexes."""
    section = f"{chunk.section}\n" if chunk.section else ""
    return f"Title: {chunk.title}\nGenre: {chunk.genre}\n{section}{chunk.text}"


def _filter(**conditions: Any) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in conditions.items()
        ]
    )


class QdrantStore:
    def __init__(
        self, url: str, collection: str, embedder: Embedder, reranker: Reranker | None
    ) -> None:
        # cloud_inference=True: Qdrant computes the BM25 vector from raw text.
        self._client = AsyncQdrantClient(url=url, cloud_inference=True, timeout=60)
        self._collection = collection
        self._embedder = embedder
        self._reranker = reranker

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

    async def rank(self, query: str, limit: int) -> list[Chunk]:
        """Top `limit` chunks: hybrid search, then the reranker on the best ones."""
        dense = await self._embedder.embed_query(query)
        keywords = models.Document(text=query, model=BM25_MODEL)
        response = await self._client.query_points(
            self._collection,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=CANDIDATES),
                models.Prefetch(query=keywords, using="bm25", limit=CANDIDATES),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=max(limit, RERANK_CANDIDATES),
            with_payload=True,
        )
        found = [_chunk(p.payload or {}) for p in response.points]
        head = found[:RERANK_CANDIDATES]
        if not head or self._reranker is None:
            return found[:limit]
        scores = await self._reranker.score(query, [_passage(c) for c in head])
        order = sorted(range(len(head)), key=lambda i: scores[i], reverse=True)
        return ([head[i] for i in order] + found[RERANK_CANDIDATES:])[:limit]

    async def search(self, query: str, limit: int) -> list[Chunk]:
        return await self._expand(await self.rank(query, limit))

    async def _expand(self, hits: list[Chunk]) -> list[Chunk]:
        """The hits in the same order, the first ones widened with their neighbours. No
        chunk appears twice: overlapping windows merge into the better hit's passage."""
        groups: list[tuple[Chunk, dict[int, Chunk]]] = []  # hit, {chunk_idx: chunk}
        for n, hit in enumerate(hits):
            found = {hit.chunk_idx: hit}
            if n < EXPAND_TOP:
                wanted = range(hit.chunk_idx - EXPAND_WINDOW, hit.chunk_idx + EXPAND_WINDOW + 1)
                story = await self.story(hit.story_id)
                found = {c.chunk_idx: c for c in story if c.chunk_idx in wanted}
            same = [g for g in groups if g[0].story_id == hit.story_id]
            if any(hit.chunk_idx in chunks for _, chunks in same):
                continue
            overlapping = next((c for _, c in same if c.keys() & found.keys()), None)
            if overlapping is None:
                groups.append((hit, found))
            else:
                overlapping.update(found)
        return [replace(hit, text=join_chunks(chunks), section="") for hit, chunks in groups]

    async def healthy(self) -> bool:
        try:
            return (await self._client.count(self._collection, exact=False)).count > 0
        except Exception:  # unreachable, or the collection has not been ingested
            return False

    async def close(self) -> None:
        await self._client.close()
        await self._embedder.close()
        if self._reranker:
            await self._reranker.close()
