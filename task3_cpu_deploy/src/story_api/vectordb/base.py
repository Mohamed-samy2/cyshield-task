"""Vector DB contract. Tools depend on this Protocol, never on Qdrant directly.

To switch database: implement `VectorStore` in a new module and change `build_store`
in `vectordb/__init__.py`.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Chunk:
    story_id: int
    title: str
    genre: str
    chunk_idx: int
    text: str


class VectorStore(Protocol):
    async def story(self, story_id: int) -> list[Chunk]:
        """All chunks of a story in order; empty if the id does not exist."""
        ...

    async def by_title(self, title: str) -> list[Chunk]:
        """First chunk of every story whose title matches exactly (case/space-insensitive)."""
        ...

    async def titles(self) -> list[str]:
        """Normalised titles of all stories, for fuzzy matching."""
        ...

    async def by_genre(self, genre: str) -> list[Chunk]:
        """First chunk of every story in the genre."""
        ...

    async def search(self, query: str, limit: int) -> list[Chunk]:
        """Top `limit` chunks for a free-text query."""
        ...

    async def close(self) -> None: ...


def normalize(text: str) -> str:
    """Case- and spacing-insensitive form used for exact title and genre lookup."""
    return " ".join(text.split()).casefold()
