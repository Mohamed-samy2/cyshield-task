"""Server-Sent Events framing. Event names the client can listen for:

tool    {"name", "arguments"}   a tool is being run; tokens received before it are not part of
                                the answer, so the client drops them
token   {"text"}                a piece of the answer
source  {"story_id", "title"}   a story the answer used
done    {"sources": [...]}      end of stream
error   {"message"}             the stream failed

The chat is stateless. The history a client sends back holds only each question and its final
answer: no tool calls, no tool results, no text written before a tool call.
"""

import json
from collections.abc import AsyncIterator
from dataclasses import asdict

from fastapi.responses import StreamingResponse

from ..services.events import ChatEvent, Done, Source, Token, ToolStarted

_NAMES: dict[type, str] = {ToolStarted: "tool", Token: "token", Source: "source", Done: "done"}


def frame(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def encode(events: AsyncIterator[ChatEvent]) -> AsyncIterator[str]:
    try:
        async for event in events:
            yield frame(_NAMES[type(event)], asdict(event))
    except Exception as error:  # surface failures to the client instead of a dropped stream
        yield frame("error", {"message": str(error) or type(error).__name__})


def sse_response(events: AsyncIterator[ChatEvent]) -> StreamingResponse:
    return StreamingResponse(
        encode(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
