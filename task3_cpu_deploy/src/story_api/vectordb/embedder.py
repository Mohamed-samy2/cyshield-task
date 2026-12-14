"""Query embedder: bge-small GGUF served by llama.cpp. Swap the class to change backend."""

from typing import Protocol

import httpx

# The embedding server takes at most 512 tokens; a longer question is cut.
MAX_QUERY_CHARS = 1_200


class Embedder(Protocol):
    async def embed_query(self, query: str) -> list[float]: ...

    async def close(self) -> None: ...


class LlamaEmbedder:
    def __init__(self, url: str, query_prefix: str = "") -> None:
        self._client = httpx.AsyncClient(base_url=url, timeout=120)
        self._prefix = query_prefix

    async def embed_query(self, query: str) -> list[float]:
        text = self._prefix + query[:MAX_QUERY_CHARS]
        reply = await self._client.post("/v1/embeddings", json={"input": text})
        return reply.raise_for_status().json()["data"][0]["embedding"]

    async def close(self) -> None:
        await self._client.aclose()
