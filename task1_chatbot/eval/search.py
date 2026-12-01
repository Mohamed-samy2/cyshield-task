"""Embedding and retrieval over the Qdrant collection built by the ingestion notebook.

Used by `retrieval_check.py`. The notebooks hold their own copy: keep them in step.
"""

import os
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

EMBEDDER_REPO = os.getenv("EMBEDDER_REPO") or "IEITYuan/Yuan-embedding-2.0-en"
QDRANT_URL = os.getenv("QDRANT_URL") or "http://localhost:6333"
COLLECTION = os.getenv("QDRANT_COLLECTION") or "stories"
BM25_MODEL = "qdrant/bm25"
MAX_TOKENS = 512

# Chunks each search method contributes before the two lists are fused.
CANDIDATES = 100
# More than the number of chunks in any story, and than the number of stories.
SCROLL_LIMIT = 2_000
MODES = ("dense", "bm25", "hybrid")


def model_name(repo: str) -> str:
    return repo.rstrip("/").split("/")[-1]


def normalize(text: str) -> str:
    """Case- and spacing-insensitive form, used for exact title and genre lookup."""
    return " ".join(text.split()).casefold()


class Embedder:
    """A sentence-transformers model. Pooling, normalisation and the query prompt come
    from the model's own configuration. QUERY_PREFIX covers models that need a prefix
    but do not declare one (bge)."""

    def __init__(self, repo: str = EMBEDDER_REPO, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(repo, device=device)
        if self.model.device.type == "cuda":
            self.model.half()
        self.model.max_seq_length = MAX_TOKENS
        self._prefix = os.getenv("QUERY_PREFIX", "")

    def count_tokens(self, text: str) -> int:
        """Content tokens, without special tokens."""
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))

    def embed_passages(self, texts: list[str], batch_size: int = 32):
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )

    def embed_query(self, query: str):
        prompt = {"prompt_name": "query"} if self.model.prompts.get("query") else {}
        if self._prefix:
            prompt = {"prompt": self._prefix}
        return self.model.encode([query], normalize_embeddings=True, **prompt)[0]


@dataclass(frozen=True)
class Chunk:
    story_id: int
    title: str
    genre: str
    chunk_idx: int
    text: str

    @classmethod
    def from_payload(cls, payload: dict) -> "Chunk":
        return cls(**{name: payload[name] for name in cls.__dataclass_fields__})


def _match(key: str, value) -> models.FieldCondition:
    kind = models.MatchAny(any=value) if isinstance(value, list) else models.MatchValue(value=value)
    return models.FieldCondition(key=key, match=kind)


class Store:
    def __init__(self, embedder, url: str = QDRANT_URL, collection: str = COLLECTION) -> None:
        # cloud_inference=True sends BM25 text to the server, which computes the vector.
        self._client = QdrantClient(url=url, cloud_inference=True, timeout=60)
        self._embedder = embedder
        self._collection = collection

    def _scroll(self, **conditions) -> list[Chunk]:
        points, _ = self._client.scroll(
            self._collection,
            scroll_filter=models.Filter(must=[_match(k, v) for k, v in conditions.items()]),
            limit=SCROLL_LIMIT,
            with_payload=True,
        )
        return [Chunk.from_payload(p.payload) for p in points]

    def catalog(self) -> list[Chunk]:
        """First chunk of every story: titles and genres."""
        return self._scroll(chunk_idx=0)

    def story(self, story_id: int) -> list[Chunk]:
        """All chunks of a story in order; empty if the id does not exist."""
        return sorted(self._scroll(story_id=story_id), key=lambda c: c.chunk_idx)

    def by_title(self, title: str) -> list[Chunk]:
        found = self._scroll(title_norm=normalize(title), chunk_idx=0)
        return sorted(found, key=lambda c: c.story_id)

    def by_genre(self, genre: str) -> list[Chunk]:
        found = self._scroll(genre=genre, chunk_idx=0)
        return sorted(found, key=lambda c: (c.title, c.story_id))

    def rank(self, query: str, limit: int, mode: str = "hybrid") -> list[Chunk]:
        """The top `limit` chunks. `hybrid` fuses the dense and BM25 ranks (RRF)."""
        if mode not in MODES:
            raise ValueError(f"unknown search mode: {mode}")
        dense = None if mode == "bm25" else self._embedder.embed_query(query).tolist()
        keywords = models.Document(text=query, model=BM25_MODEL)
        if mode == "hybrid":
            args = {
                "prefetch": [
                    models.Prefetch(query=dense, using="dense", limit=CANDIDATES),
                    models.Prefetch(query=keywords, using="bm25", limit=CANDIDATES),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        else:
            args = {"query": dense if mode == "dense" else keywords, "using": mode}
        points = self._client.query_points(
            self._collection, limit=limit, with_payload=True, **args
        ).points
        return [Chunk.from_payload(p.payload) for p in points]
