from langchain_core.messages import AIMessageChunk
from langchain_core.tools import tool


class FakeLlm:
    """Replays scripted replies and records what it was asked."""

    def __init__(self, *replies: AIMessageChunk) -> None:
        self.replies = list(replies)
        self.seen: list[tuple[list, bool]] = []
        self._offered = False

    def bind_tools(self, tools):
        bound = FakeLlm()
        bound.replies, bound.seen, bound._offered = self.replies, self.seen, True
        return bound

    async def astream(self, messages):
        self.seen.append((list(messages), self._offered))
        assert self.replies, "unexpected model call"
        yield self.replies.pop(0)


def says(content: str) -> AIMessageChunk:
    return AIMessageChunk(content=content)


def calls(name: str, arguments: str = '{"query": "x"}') -> AIMessageChunk:
    chunk = {"name": name, "args": arguments, "id": "c1", "index": 0}
    return AIMessageChunk(content="", tool_call_chunks=[chunk])


def fake_tools(log: list, text: str = "story text", empty: bool = False):
    from chatbot.api.tools import Source

    sources = (
        [] if empty else [Source(7, "Seven", "Horror", "…"), Source(8, "Eight", "Horror", "…")]
    )

    def get_story(story_id: int):
        """Read a story."""
        log.append(("get_story", {"story_id": story_id}))
        return text, sources

    def search_stories(query: str):
        """Search stories."""
        log.append(("search_stories", {"query": query}))
        return text, sources

    return [
        tool(f.__name__, response_format="content_and_artifact")(f)
        for f in (get_story, search_stories)
    ]
