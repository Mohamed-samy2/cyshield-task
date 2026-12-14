"""Vector DB factory: the only place that knows which implementation is used."""

from ..config import Settings
from .base import Chunk, VectorStore, join_chunks, normalize
from .embedder import LlamaEmbedder
from .qdrant_store import QdrantStore
from .reranker import LlamaReranker

__all__ = ["Chunk", "VectorStore", "build_store", "join_chunks", "normalize"]


def build_store(settings: Settings) -> VectorStore:
    embedder = LlamaEmbedder(settings.embedder_url, settings.query_prefix)
    # RERANKER_URL= (empty) turns reranking off.
    reranker = LlamaReranker(settings.reranker_url) if settings.reranker_url else None
    return QdrantStore(settings.qdrant_url, settings.qdrant_collection, embedder, reranker)
