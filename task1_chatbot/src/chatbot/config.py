"""Settings. Environment variables override the defaults."""

import os
from pathlib import Path


def env(name: str, default: str) -> str:
    return os.getenv(name) or default


# Folder holding the data/ and models/ directories shared by all tasks: the repository root.
SHARED = Path(env("SHARED_DIR", str(Path(__file__).resolve().parents[3])))

DATASET_REPO = "FareedKhan/1k_stories_100_genre"
DATASET_FILE = "1k_stories_100_genre.csv"
RAW_DIR = SHARED / "data" / "raw"

EMBEDDER_REPO = "BAAI/bge-base-en-v1.5"
EMBEDDER_DIR = Path(env("EMBEDDER_DIR", str(SHARED / "models" / "bge-base")))
EMBEDDING_DIM = 768
GGUF_DIR = SHARED / "models" / "gguf"
MAX_TOKENS = 512
# bge asks for this prefix on queries only, not on stored passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

QDRANT_URL = env("QDRANT_URL", "http://localhost:6333")
COLLECTION = env("QDRANT_COLLECTION", "stories")
BM25_MODEL = "qdrant/bm25"

LLM_BASE_URL = env("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_MODEL = env("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
TOP_K = int(env("TOP_K", "5"))
SESSION_TTL_MINUTES = int(env("SESSION_TTL_MINUTES", "30"))
