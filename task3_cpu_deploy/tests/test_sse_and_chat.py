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
        require_tool: bool = False,
        adapter: str = "base",
    ) -> AsyncIterator[Any]:
        self.round += 1
        assert require_tool == (self.round == 1)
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


async def test_sse_frames() -> None:
    async def gen() -> AsyncIterator[Token]:
        yield Token("hi")

    assert [f async for f in encode(gen())] == ['event: token\ndata: {"text": "hi"}\n\n']
