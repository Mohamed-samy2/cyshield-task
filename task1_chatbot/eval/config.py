"""Settings shared by the pipeline files. Environment variables override the defaults."""

import os

EMBEDDER_REPO = os.getenv("EMBEDDER_REPO") or "IEITYuan/Yuan-embedding-2.0-en"
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "")  # for models that need one but do not declare it
QDRANT_URL = os.getenv("QDRANT_URL") or "http://localhost:6333"
COLLECTION = os.getenv("QDRANT_COLLECTION") or "stories"
BM25_MODEL = "qdrant/bm25"

MAX_TOKENS = 1024  # embedder input limit
MIN_CHUNK_TOKENS = 30  # chunking: a chunk is closed once it reaches this size
UPSERT_BATCH = 256

DATASET_REPO = "FareedKhan/1k_stories_100_genre"
DATASET_REVISION = "c13f99d8b59118f63f9f67876e9e67b90578315f"
DATASET_FILE = "1k_stories_100_genre.csv"


def model_name(repo: str) -> str:
    return repo.rstrip("/").split("/")[-1]
