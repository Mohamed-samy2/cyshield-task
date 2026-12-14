"""Reranking and neighbour expansion of the Qdrant store, without Qdrant or models."""

import pytest

from story_api.vectordb import Chunk, join_chunks, qdrant_store
from story_api.vectordb.qdrant_store import QdrantStore

STORY = [Chunk(1, "T", "G", i, f"c{i}", "Chapter 1" if i < 2 else "Chapter 2") for i in range(5)]


class FakeStore(QdrantStore):
    def __init__(self) -> None:
        pass

    async def story(self, story_id: int) -> list[Chunk]:
        return STORY


def test_headings_appear_where_the_chapter_changes() -> None:
    text = join_chunks({c.chunk_idx: c for c in STORY[1:4]})
    assert text == "Chapter 1\nc1\nChapter 2\nc2\nc3"


async def test_neighbours_merge_without_repeating_a_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qdrant_store, "EXPAND_TOP", 3)  # merging needs several expanded hits
    hits = await FakeStore()._expand([STORY[1], STORY[3], STORY[2]])  # pyright: ignore[reportPrivateUsage]
    assert len(hits) == 1 and hits[0].chunk_idx == 1
    assert [line for line in hits[0].text.split("\n") if line.startswith("c")] == [
        f"c{i}" for i in range(5)
    ]
