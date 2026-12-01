"""Embedding and retrieval over the Qdrant collection built by the ingestion notebook.

Shared by `retrieval_check.py` and the Colab notebooks, so what is evaluated is what answers.
"""

import os
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

EMBEDDER_REPO = os.getenv("EMBEDDER_REPO") or "IEITYuan/Yuan-embedding-2.0-en"
QDRANT_URL = os.getenv("QDRANT_URL") or "http://localhost:6333"
COLLECTION = os.getenv("QDRANT_COLLECTION") or "stories"
BM25_MODEL = "qdrant/bm25"
MAX_TOKENS = 512

# Chunks each search method contributes before fusion, and fused chunks fetched
# before grouping them by story.
CANDIDATES = 100
POOL = 200
MATCHES_PER_STORY = 3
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


@dataclass(frozen=True)
class Hit:
    """A search result: the matched chunks plus their neighbours, in story order."""

    best_match: Chunk
    passages: list[Chunk]


def group_by_story(scored: list[tuple[float, Chunk]], limit: int) -> list[list[Chunk]]:
    """The top `limit` stories in score order, each with its best chunks.
    Ties are broken by story and chunk number so results are repeatable."""
    groups: dict[int, list[Chunk]] = {}
    for _, chunk in sorted(scored, key=lambda s: (-s[0], s[1].story_id, s[1].chunk_idx)):
        group = groups.get(chunk.story_id)
        if group is None:
            if len(groups) < limit:
                groups[chunk.story_id] = [chunk]
        elif len(group) < MATCHES_PER_STORY:
            group.append(chunk)
    return list(groups.values())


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

    def rank(self, query: str, limit: int, mode: str = "hybrid") -> list[list[Chunk]]:
        """Best chunks of the top stories. `hybrid` fuses dense and BM25 ranks (RRF).

        Chunks are grouped here: Qdrant's grouped query gave unstable hybrid rankings.
        """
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
            self._collection, limit=POOL, with_payload=True, **args
        ).points
        return group_by_story([(p.score, Chunk.from_payload(p.payload)) for p in points], limit)

    def search(self, query: str, limit: int) -> list[Hit]:
        hits = []
        for matches in self.rank(query, limit):
            best = matches[0]
            wanted = sorted(
                {i for c in matches for i in range(c.chunk_idx - 1, c.chunk_idx + 2) if i >= 0}
            )
            passages = self._scroll(story_id=best.story_id, chunk_idx=wanted)
            hits.append(Hit(best, sorted(passages, key=lambda c: c.chunk_idx)))
        return hits
