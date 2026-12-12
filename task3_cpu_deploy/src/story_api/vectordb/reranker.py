"""Cross-encoder that scores (question, passage) pairs: the Granite reranker GGUF served by
llama.cpp with --reranking. Only the order of the scores is used."""

from typing import Protocol

import httpx

from .embedder import MAX_QUERY_CHARS


class Reranker(Protocol):
    async def score(self, query: str, passages: list[str]) -> list[float]: ...

    async def close(self) -> None: ...


class LlamaReranker:
    def __init__(self, url: str) -> None:
        self._client = httpx.AsyncClient(base_url=url, timeout=120)

    async def score(self, query: str, passages: list[str]) -> list[float]:
        reply = await self._client.post(
            "/v1/rerank", json={"query": query[:MAX_QUERY_CHARS], "documents": passages}
        )
        results = reply.raise_for_status().json()["results"]  # best first
        scores = {r["index"]: float(r["relevance_score"]) for r in results}
        return [scores[i] for i in range(len(passages))]

    async def close(self) -> None:
        await self._client.aclose()
