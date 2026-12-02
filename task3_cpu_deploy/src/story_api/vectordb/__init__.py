"""Vector DB factory: the only place that knows which implementation is used."""

from ..config import Settings
from .base import Chunk, VectorStore, normalize
from .embedder import FastEmbedder
from .qdrant_store import QdrantStore

__all__ = ["Chunk", "VectorStore", "build_store", "normalize"]


def build_store(settings: Settings) -> VectorStore:
    embedder = FastEmbedder(settings.embedder_model, settings.query_prefix)
    return QdrantStore(settings.qdrant_url, settings.qdrant_collection, embedder)
