"""Query embedder. Runs on CPU via ONNX (fastembed). Swap the class to change backend."""

import asyncio
from typing import Protocol

from fastembed import TextEmbedding


class Embedder(Protocol):
    async def embed_query(self, query: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model: str, query_prefix: str = "") -> None:
        self._model = TextEmbedding(model_name=model)
        self._prefix = query_prefix

    def _embed(self, query: str) -> list[float]:
        vector = next(iter(self._model.embed([self._prefix + query])))
        return vector.tolist()

    async def embed_query(self, query: str) -> list[float]:
        # ONNX inference is blocking: keep it off the event loop.
        return await asyncio.to_thread(self._embed, query)
