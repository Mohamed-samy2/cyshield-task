"""LLM contract. Services depend on this Protocol, not on llama.cpp or the OpenAI SDK.

To switch backend (vLLM, Ollama, a hosted API): implement `LLMClient` and change
`build_llm` in `llm/__init__.py`.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

Message = dict[str, Any]  # OpenAI chat message


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class Completed:
    """Last event of a stream: the full text and any tool calls the model made."""

    text: str
    tool_calls: tuple[ToolCall, ...]


StreamEvent = TextDelta | Completed
Adapter = Literal["base", "classifier"]


class LLMClient(Protocol):
    def stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        require_tool: bool = False,
        adapter: Adapter = "base",
    ) -> AsyncIterator[StreamEvent]: ...

    async def complete(
        self,
        messages: list[Message],
        *,
        adapter: Adapter = "base",
        grammar: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, float]:
        """The reply and the product of its token probabilities."""
        ...

    async def truncate(self, text: str, max_tokens: int) -> str:
        """The text, cut to its first `max_tokens` tokens."""
        ...

    async def healthy(self) -> bool: ...

    async def close(self) -> None: ...
