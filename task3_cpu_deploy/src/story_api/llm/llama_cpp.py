"""llama.cpp server client (OpenAI-compatible `/v1`).

One server holds the base GGUF plus the genre LoRA. Per request we pick the adapter by
sending its scale: 0 for chat (unmodified base), 1 for classification.
"""

from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from ..config import Settings
from .base import Adapter, Completed, LLMClient, Message, StreamEvent, TextDelta, ToolCall


class LlamaCppClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._client = AsyncOpenAI(base_url=settings.llm_base_url, api_key="none", timeout=300)

    def _extra(self, adapter: Adapter) -> dict[str, Any]:
        scale = 1.0 if adapter == "classifier" else 0.0
        return {"lora": [{"id": self._s.llm_lora_id, "scale": scale}], "cache_prompt": True}

    async def stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        adapter: Adapter = "base",
    ) -> AsyncIterator[StreamEvent]:
        options: dict[str, Any] = {"tools": tools, "tool_choice": "auto"} if tools else {}
        response = await self._client.chat.completions.create(
            model=self._s.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self._s.llm_temperature,
            max_tokens=self._s.llm_max_tokens,
            stream=True,
            extra_body=self._extra(adapter),
            **options,
        )
        text: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        async for part in response:
            if not part.choices:
                continue
            delta = part.choices[0].delta
            if delta.content:
                text.append(delta.content)
                yield TextDelta(delta.content)
            for call in delta.tool_calls or []:  # arguments arrive in fragments
                slot = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                slot["id"] = call.id or slot["id"]
                if call.function:
                    slot["name"] += call.function.name or ""
                    slot["arguments"] += call.function.arguments or ""
        yield Completed(
            "".join(text),
            tuple(
                ToolCall(c["id"] or f"call_{i}", c["name"], c["arguments"] or "{}")
                for i, c in sorted(calls.items())
            ),
        )

    async def complete(
        self,
        messages: list[Message],
        *,
        adapter: Adapter = "base",
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        options: dict[str, Any] = {}
        if json_schema:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "out", "strict": True, "schema": json_schema},
            }
        reply = await self._client.chat.completions.create(
            model=self._s.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0,
            max_tokens=max_tokens or self._s.llm_max_tokens,
            extra_body=self._extra(adapter),
            **options,
        )
        return reply.choices[0].message.content or ""

    async def close(self) -> None:
        await self._client.close()
