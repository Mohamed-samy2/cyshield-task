"""The four story tools (same behaviour as the task 1 notebook)."""

import difflib
from typing import Any

from ..vectordb import Chunk, VectorStore, join_chunks, normalize
from .base import Tool, ToolResult

TOP_K = 5
FUZZY_CUTOFF = 0.7
PAGE_SIZE = 5


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _header(chunk: Chunk) -> str:
    return f"Story ID {chunk.story_id} | Title: {chunk.title} | Genre: {chunk.genre}"


def _full_story(chunks: list[Chunk]) -> str:
    return f"{_header(chunks[0])}\n{join_chunks({c.chunk_idx: c for c in chunks})}"


class _StoreTool(Tool):
    def __init__(self, store: VectorStore) -> None:
        self.store = store


class GetStory(_StoreTool):
    name = "get_story"
    description = "Read the full text of one story by its numeric ID."
    parameters: dict[str, Any] = {"story_id": {"type": "integer"}}
    required = ("story_id",)

    async def run(self, story_id: int) -> ToolResult:
        chunks = await self.store.story(int(story_id))
        if not chunks:
            return ToolResult(f"There is no story with ID {story_id}.")
        return ToolResult(_full_story(chunks), [chunks[0]])


class FindStoryByTitle(_StoreTool):
    name = "find_story_by_title"
    description = "Read a story by its title; a close but inexact title is fuzzy-matched."
    parameters: dict[str, Any] = {"title": {"type": "string"}}
    required = ("title",)

    async def run(self, title: str) -> ToolResult:
        found = await self.store.by_title(title)
        if found:
            texts = [_full_story(await self.store.story(c.story_id)) for c in found]
            return ToolResult("\n\n".join(texts), found)
        close = difflib.get_close_matches(
            normalize(title), await self.store.titles(), n=3, cutoff=FUZZY_CUTOFF
        )
        matches = [c for key in close for c in await self.store.by_title(key)]
        if not matches:
            return ToolResult(f'No story has a title like "{title}". Try search_stories instead.')
        if len(close) == 1:
            texts = [_full_story(await self.store.story(c.story_id)) for c in matches]
            return ToolResult(
                f'No exact title "{title}"; closest match:\n' + "\n\n".join(texts), matches
            )
        lines = [f'No exact title "{title}". Closest titles (use get_story with the ID):']
        lines += [f"- ID {c.story_id} | {c.title} | Genre: {c.genre}" for c in matches]
        return ToolResult("\n".join(lines), matches)


class ListStoriesByGenre(_StoreTool):
    name = "list_stories_by_genre"
    description = f"List stories of one genre, {PAGE_SIZE} per page."
    parameters: dict[str, Any] = {"genre": {"type": "string"}, "page": {"type": "integer"}}
    required = ("genre",)

    def __init__(self, store: VectorStore, genres: list[str]) -> None:
        super().__init__(store)
        self._genres = genres

    async def run(self, genre: str, page: int = 1) -> ToolResult:
        wanted = normalize(genre)
        name = next((g for g in self._genres if normalize(g) == wanted), None)
        if not name:
            return ToolResult(f'There is no genre named "{genre}".')
        stories = await self.store.by_genre(name)
        page = max(int(page), 1)
        shown = stories[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
        pages = -(-len(stories) // PAGE_SIZE)
        lines = [f"Genre {name} ({len(stories)} stories). Page {page} of {pages}:"]
        lines += [
            f"- ID {c.story_id} | {c.title} | Genre: {c.genre}: {_clip(c.text, 160)}" for c in shown
        ]
        return ToolResult("\n".join(lines), shown)


class SearchStories(_StoreTool):
    name = "search_stories"
    description = "Search story passages by theme, plot, characters, setting or any detail."
    parameters: dict[str, Any] = {"query": {"type": "string"}}
    required = ("query",)

    async def run(self, query: str) -> ToolResult:
        chunks = await self.store.search(str(query), TOP_K)
        if not chunks:
            return ToolResult("No stories matched.")
        return ToolResult("\n\n".join(f"{_header(c)}\n{c.text}" for c in chunks), chunks)
