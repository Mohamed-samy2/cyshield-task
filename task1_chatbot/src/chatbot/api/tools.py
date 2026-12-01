"""The LangChain tools the model uses to read stories.

Each tool returns the text for the model and, as its artifact, the stories it read.
"""

from dataclasses import asdict, dataclass

from langchain_core.tools import BaseTool, tool

from chatbot.search import Chunk, Hit
from chatbot.text import normalize

GET_STORY = "get_story"
FIND_BY_TITLE = "find_story_by_title"
LIST_BY_GENRE = "list_stories_by_genre"
SEARCH = "search_stories"

PAGE_SIZE = 10
SNIPPET_CHARS = 200
# Text per search result, so every result fits the tool budget.
PASSAGE_CHARS = 3_000


@dataclass(frozen=True)
class Source:
    story_id: int
    title: str
    genre: str
    snippet: str

    def as_dict(self) -> dict:
        return asdict(self)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _source(chunk: Chunk) -> Source:
    return Source(chunk.story_id, chunk.title, chunk.genre, _clip(chunk.text, SNIPPET_CHARS))


def _header(chunk: Chunk) -> str:
    return f"Story ID {chunk.story_id} | Title: {chunk.title} | Genre: {chunk.genre}"


def _full_story(chunks: list[Chunk]) -> str:
    return "\n".join([_header(chunks[0]), *(c.text for c in chunks)])


def _format_hit(hit: Hit) -> str:
    body, previous = "", None
    for passage in hit.passages:
        if previous is not None and previous + 1 != passage.chunk_idx:
            body += "\n[...]"
        body += "\n" + passage.text
        previous = passage.chunk_idx
    return _header(hit.best_match) + _clip(body, PASSAGE_CHARS)


def build_tools(store, genres: list[str], top_k: int) -> list[BaseTool]:
    @tool(GET_STORY, response_format="content_and_artifact")
    def get_story(story_id: int):
        """Read the full text of one story by its numeric ID."""
        chunks = store.story(story_id)
        if not chunks:
            return f"There is no story with ID {story_id}.", []
        return _full_story(chunks), [_source(chunks[0])]

    @tool(FIND_BY_TITLE, response_format="content_and_artifact")
    def find_story_by_title(title: str):
        """Read a story by its exact title."""
        found = store.by_title(title)
        if not found:
            return f'No story is titled "{title}". Try {SEARCH} instead.', []
        stories = [_full_story(store.story(first.story_id)) for first in found]
        return "\n\n".join(stories), [_source(first) for first in found]

    @tool(LIST_BY_GENRE, response_format="content_and_artifact")
    def list_stories_by_genre(genre: str, page: int = 1):
        """List stories of one genre, 10 per page."""
        wanted = normalize(genre)
        name = next((g for g in genres if normalize(g) == wanted), None)
        if name is None:
            words = set(wanted.split())
            similar = [g for g in genres if words & set(normalize(g).split())]
            return (
                f'There is no genre "{genre}". Similar genres: {", ".join(similar) or "none"}.',
                [],
            )
        stories = store.by_genre(name)
        page = max(page, 1)
        shown = stories[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
        lines = [f"- ID {c.story_id} | {c.title}: {_clip(c.text, 160)}" for c in shown]
        pages = -(-len(stories) // PAGE_SIZE)
        header = f"Genre {name} has {len(stories)} stories. Page {page} of {pages}:"
        return "\n".join([header, *lines]), [_source(c) for c in shown]

    @tool(SEARCH, response_format="content_and_artifact")
    def search_stories(query: str):
        """Search all stories by theme, plot, characters, setting or any detail."""
        hits = store.search(query, top_k)
        if not hits:
            return "No stories matched.", []
        return "\n\n".join(map(_format_hit, hits)), [_source(h.best_match) for h in hits]

    return [get_story, find_story_by_title, list_stories_by_genre, search_stories]
