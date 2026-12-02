"""Tool factory: the list of tools the chat model can call."""

from ..vectordb import VectorStore
from .base import Tool, ToolRegistry, ToolResult
from .story_tools import FindStoryByTitle, GetStory, ListStoriesByGenre, SearchStories

__all__ = ["Tool", "ToolRegistry", "ToolResult", "build_tools"]


def build_tools(store: VectorStore, genres: list[str]) -> ToolRegistry:
    return ToolRegistry(
        [
            GetStory(store),
            FindStoryByTitle(store),
            ListStoriesByGenre(store, genres),
            SearchStories(store),
        ]
    )
