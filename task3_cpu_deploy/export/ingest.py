"""Builds the collection with task 1's cleaning, chunking and store, embedding with the same
GGUF server the API queries. **Deletes and rebuilds the collection.**

Runs in the ingest container: docker compose --profile tools run --rm ingest
"""

import os
import sys

import httpx
import numpy as np

sys.path.insert(0, "/eval")

from chunking import build_chunks, embedding_text  # noqa: E402
from dataset import load_dataset  # noqa: E402
from store import Store  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

MAX_TOKENS = 512  # the embedding server's limit


class GgufEmbedder:
    """What task 1's Store needs from an embedder, over llama.cpp's HTTP API."""

    def __init__(self, url: str) -> None:
        self._client = httpx.Client(base_url=url, timeout=600)

    def count_tokens(self, text: str) -> int:
        reply = self._client.post("/tokenize", json={"content": text, "add_special": False})
        return len(reply.raise_for_status().json()["tokens"])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        reply = self._client.post("/v1/embeddings", json={"input": texts})
        data = sorted(reply.raise_for_status().json()["data"], key=lambda d: d["index"])
        return np.array([d["embedding"] for d in data])

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


def main() -> None:
    df = load_dataset()
    embedder = GgufEmbedder(os.environ["EMBEDDER_URL"])
    rows = build_chunks(df, embedder.count_tokens)
    longest = max(embedder.count_tokens(embedding_text(r)) for r in rows)
    assert longest + 2 <= MAX_TOKENS, f"a chunk is too long ({longest} tokens)"
    print(f"{len(df)} stories -> {len(rows)} chunks (longest {longest} tokens)")

    store = Store(embedder)
    store.recreate(dim=len(embedder.embed_query("vector size")))
    store.upsert(rows, progress=tqdm)
    chunks, stories = store.count()
    print(f"stored {chunks} chunks, {stories} stories")
    assert chunks == len(rows) and stories == len(df), "ingestion is incomplete"


if __name__ == "__main__":
    main()
