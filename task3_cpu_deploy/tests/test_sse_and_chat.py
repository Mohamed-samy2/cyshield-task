"""Chat loop and SSE framing with a fake LLM and fake tools (no servers needed)."""

from collections.abc import AsyncIterator
from typing import Any

from story_api.api.sse import encode
from story_api.config import Settings
from story_api.llm import Completed, TextDelta, ToolCall
from story_api.services.chat_service import ChatService
from story_api.services.events import Done, Token, ToolStarted
from story_api.tools import ToolRegistry, ToolResult
from story_api.tools.base import Tool
from story_api.vectordb import Chunk


class FakeLLM:
    def __init__(self) -> None:
        self.round = 0

    async def stream(
        self,
        messages: Any,
        *,
        tools: Any = None,
        adapter: str = "base",
    ) -> AsyncIterator[Any]:
        self.round += 1
        if self.round == 1:
            yield Completed("", (ToolCall("1", "echo", '{"x": 1}'),))
        else:
            yield TextDelta("Moon Tale ")
            yield TextDelta("(ID 7)")
            yield Completed("Moon Tale (ID 7)", ())


class Echo(Tool):
    name, description, parameters = "echo", "echo", {"x": {"type": "integer"}}

    async def run(self, x: int) -> ToolResult:
        return ToolResult("ok", [Chunk(7, "Moon Tale", "Sci-Fi", 0, "text")])


async def test_tool_round_then_streamed_answer() -> None:
    service = ChatService(FakeLLM(), ToolRegistry([Echo()]), ["Sci-Fi"], Settings())  # type: ignore[arg-type]
    events = [e async for e in service.ask("q", [])]
    assert isinstance(events[0], ToolStarted)
    assert "".join(e.text for e in events if isinstance(e, Token)) == "Moon Tale (ID 7)"
    done = events[-1]
    assert isinstance(done, Done) and done.sources[0].story_id == 7


class SkipsLookup:
    """Answers the first question without a tool, then from the tool result."""

    def __init__(self) -> None:
        self.round = 0

    async def stream(
        self, messages: Any, *, tools: Any = None, adapter: str = "base"
    ) -> AsyncIterator[Any]:
        self.round += 1
        if self.round == 1:
            yield TextDelta("From memory")
            yield Completed("From memory", ())
        else:
            assert messages[-1]["role"] in ("tool", "user")
            yield TextDelta("Moon Tale (ID 7)")
            yield Completed("Moon Tale (ID 7)", ())


class Search(Echo):
    name, description, parameters = "search_stories", "search", {"query": {"type": "string"}}

    async def run(self, query: str) -> ToolResult:  # type: ignore[override]
        return ToolResult(f"found: {query}", [Chunk(7, "Moon Tale", "Sci-Fi", 0, "text")])


async def test_first_question_without_a_lookup_is_searched() -> None:
    service = ChatService(SkipsLookup(), ToolRegistry([Search()]), ["Sci-Fi"], Settings())  # type: ignore[arg-type]
    events = [e async for e in service.ask("the moon story", [])]
    started = [e for e in events if isinstance(e, ToolStarted)]
    assert [(e.name, e.arguments) for e in started] == [
        ("search_stories", '{"query": "the moon story"}')
    ]
    assert isinstance(events[-1], Done) and events[-1].sources[0].story_id == 7


async def test_follow_up_without_a_lookup_is_not_searched() -> None:
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    llm = SkipsLookup()
    llm.round = 1  # the next call is the plain answer
    service = ChatService(llm, ToolRegistry([Search()]), ["Sci-Fi"], Settings())  # type: ignore[arg-type]
    events = [e async for e in service.ask("and then?", history)]  # type: ignore[arg-type]
    assert not any(isinstance(e, ToolStarted) for e in events)


async def test_greeting_is_not_searched() -> None:
    for text in ("Hi there!", "hello", "Thank you so much.", "Good morning"):
        service = ChatService(SkipsLookup(), ToolRegistry([Search()]), ["Sci-Fi"], Settings())  # type: ignore[arg-type]
        events = [e async for e in service.ask(text, [])]
        assert not any(isinstance(e, ToolStarted) for e in events), text


async def test_story_question_that_starts_like_a_greeting_is_searched() -> None:
    service = ChatService(SkipsLookup(), ToolRegistry([Search()]), ["Sci-Fi"], Settings())  # type: ignore[arg-type]
    events = [e async for e in service.ask("Hi, what is story 7 about?", [])]
    assert any(isinstance(e, ToolStarted) for e in events)


async def test_sse_frames() -> None:
    async def gen() -> AsyncIterator[Token]:
        yield Token("hi")

    assert [f async for f in encode(gen())] == ['event: token\ndata: {"text": "hi"}\n\n']
