"""Chat orchestration: the tool-calling loop, streamed.

The model may call tools for up to `max_tool_rounds` rounds, then must answer. Tokens are
streamed as they are produced (the text a model emits before a tool call is streamed too).
"""

import json
import re
from collections.abc import AsyncIterator

from ..config import Settings
from ..llm import Completed, LLMClient, Message, TextDelta, ToolCall
from ..prompts import render
from ..tools import ToolRegistry
from .events import ChatEvent, Done, Source, Token, ToolStarted

NOT_FOUND = "I couldn't find that in the stories."

# A greeting, thanks or goodbye on its own: answered without a search.
_SMALL_TALK = re.compile(
    r"(hi|hello|hey|hiya|howdy|good (morning|afternoon|evening)|thanks|thank you|thx|cheers|"
    r"bye|goodbye|see you|ok|okay|great|cool|who are you|what can you do|help)"
    r"( (there|ben|again|so much|a lot|very much|you))*",
    re.IGNORECASE,
)


def _is_small_talk(text: str) -> bool:
    return _SMALL_TALK.fullmatch(re.sub(r"[^\w ]+", "", text).strip()) is not None


class ChatService:
    def __init__(
        self, llm: LLMClient, tools: ToolRegistry, genres: list[str], settings: Settings
    ) -> None:
        self._llm, self._tools, self._genres, self._s = llm, tools, genres, settings

    def _system(self) -> Message:
        content = render("chat_system", not_found=NOT_FOUND)
        return {"role": "system", "content": content}

    def _trim(self, history: list[Message]) -> list[Message]:
        """Drop the oldest messages until the history fits the character budget."""
        kept = list(history)
        while (
            len(kept) > 1
            and sum(len(m.get("content") or "") for m in kept) > self._s.max_history_chars
        ):
            kept.pop(0)
        return kept

    async def ask(self, question: str, history: list[Message]) -> AsyncIterator[ChatEvent]:
        messages = [self._system(), *self._trim(history), {"role": "user", "content": question}]
        sources: dict[int, str] = {}
        budget = self._s.tool_budget_chars
        answer = ""

        for round_no in range(self._s.max_tool_rounds + 1):
            allow_tools = round_no < self._s.max_tool_rounds
            done: Completed | None = None
            async for event in self._llm.stream(
                messages,
                tools=self._tools.specs() if allow_tools else None,
            ):
                if isinstance(event, TextDelta):
                    yield Token(event.text)
                else:
                    done = event
            assert done is not None
            if (
                allow_tools
                and round_no == 0
                and not history
                and not done.tool_calls
                and not _is_small_talk(question)
            ):
                # The model skipped the lookup on a first question that is not small talk.
                # Search with the question ourselves, so it is not answered from memory.
                # A client drops the text it has when the `tool` event arrives.
                query = json.dumps({"query": question})
                done = Completed("", (ToolCall("lookup", "search_stories", query),))
            answer = done.text
            if not (allow_tools and done.tool_calls):
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": done.text,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        }
                        for c in done.tool_calls
                    ],
                }
            )
            for call in done.tool_calls:
                yield ToolStarted(call.name, call.arguments)
                try:
                    arguments = json.loads(call.arguments)
                except json.JSONDecodeError:
                    arguments = None
                if not isinstance(arguments, dict):
                    result_text, found = "Invalid arguments: not a JSON object.", []
                else:
                    result = await self._tools.run(call.name, arguments)
                    result_text, found = result.text, result.sources
                kept = self._fit(result_text, budget)
                budget -= min(len(result_text), budget)
                for chunk in found:
                    sources.setdefault(chunk.story_id, chunk.title)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": kept})

        cited = tuple(Source(i, t) for i, t in self._cited(answer, sources).items())
        for source in cited:
            yield source
        yield Done(cited)

    @staticmethod
    def _fit(text: str, budget: int) -> str:
        if budget <= 0:
            return "(no room left for more story text)"
        return text if len(text) <= budget else text[:budget] + "\n(text cut off)"

    @staticmethod
    def _cited(answer: str, sources: dict[int, str]) -> dict[int, str]:
        """No sources for a not-found answer; otherwise those the answer names (else all)."""
        if answer.startswith(NOT_FOUND.rstrip(".")):
            return {}
        lower = answer.casefold()
        named = {i: t for i, t in sources.items() if t.casefold() in lower or str(i) in lower}
        return named or sources
