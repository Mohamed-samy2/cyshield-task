"""Shared settings for ingestion and retrieval checks."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_REPO = "FareedKhan/1k_stories_100_genre"
DATASET_FILE = "1k_stories_100_genre.csv"
RAW_DIR = ROOT / "data" / "raw"

EMBEDDER_REPO = "BAAI/bge-base-en-v1.5"
EMBEDDER_DIR = ROOT / "models" / "bge-base"
EMBEDDING_DIM = 768
MAX_TOKENS = 512
# bge asks for this prefix on queries only, not on stored passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

QDRANT_URL = os.getenv("QDRANT_URL_LOCAL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "stories")
BM25_MODEL = "qdrant/bm25"
