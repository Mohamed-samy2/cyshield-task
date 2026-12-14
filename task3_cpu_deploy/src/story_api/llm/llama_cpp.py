"""llama.cpp server client (OpenAI-compatible `/v1`).

One server holds the base GGUF plus the genre LoRA. Per request we pick the adapter by
sending its scale: 0 for chat (unmodified base), 1 for classification.
"""

import math
from collections.abc import AsyncIterator
from typing import Any

import httpx
from openai import AsyncOpenAI

from ..config import Settings
from .base import Adapter, Completed, LLMClient, Message, StreamEvent, TextDelta, ToolCall


class LlamaCppClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        # A CPU model with a queue can take minutes; retrying would only lengthen the queue.
        self._client = AsyncOpenAI(
            base_url=settings.llm_base_url, api_key="none", timeout=900, max_retries=0
        )
        # llama.cpp's own endpoints (tokenize, health) live above /v1.
        self._native = httpx.AsyncClient(
            base_url=settings.llm_base_url.removesuffix("/v1"), timeout=60
        )

    def _extra(self, adapter: Adapter) -> dict[str, Any]:
        scale = 1.0 if adapter == "classifier" else 0.0
        # The prompt cache does not track adapters, so the classifier never reuses it.
        return {
            "lora": [{"id": self._s.llm_lora_id, "scale": scale}],
            "cache_prompt": adapter == "base",
        }

    async def stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        require_tool: bool = False,
        adapter: Adapter = "base",
    ) -> AsyncIterator[StreamEvent]:
        choice = "required" if require_tool else "auto"
        options: dict[str, Any] = {"tools": tools, "tool_choice": choice} if tools else {}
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
        async with response:  # closing it stops generation if the client goes away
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
        grammar: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, float]:
        extra = self._extra(adapter)
        if grammar:
            extra["grammar"] = grammar
        reply = await self._client.chat.completions.create(
            model=self._s.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0,
            max_tokens=max_tokens or self._s.llm_max_tokens,
            logprobs=True,
            extra_body=extra,
        )
        choice = reply.choices[0]
        tokens = (choice.logprobs.content if choice.logprobs else None) or []
        return choice.message.content or "", math.exp(sum(t.logprob for t in tokens))

    async def truncate(self, text: str, max_tokens: int) -> str:
        reply = await self._native.post("/tokenize", json={"content": text, "add_special": False})
        tokens = reply.raise_for_status().json()["tokens"]
        if len(tokens) <= max_tokens:
            return text
        reply = await self._native.post("/detokenize", json={"tokens": tokens[:max_tokens]})
        return reply.raise_for_status().json()["content"]

    async def healthy(self) -> bool:
        try:
            return (await self._native.get("/health", timeout=5)).is_success
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        await self._client.close()
        await self._native.aclose()
