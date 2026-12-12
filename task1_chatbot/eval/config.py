"""Settings shared by the pipeline files. Environment variables override the defaults."""

import os

EMBEDDER_REPO = os.getenv("EMBEDDER_REPO") or "BAAI/bge-large-en-v1.5"
# For models that need a query prefix but do not declare it (the bge-*-en models).
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
QUERY_PREFIX = os.getenv("QUERY_PREFIX") or (
    BGE_PREFIX if EMBEDDER_REPO.startswith("BAAI/bge-") and "-en" in EMBEDDER_REPO else ""
)
# Some repos ship their own Python code, which runs when the model loads. Off by default: read
# the code first, then set this and pin EMBEDDER_REVISION to the commit you read.
TRUST_REMOTE_CODE = os.getenv("TRUST_REMOTE_CODE") == "1"
EMBEDDER_REVISION = os.getenv("EMBEDDER_REVISION") or None
QDRANT_URL = os.getenv("QDRANT_URL") or "http://localhost:6333"
COLLECTION = os.getenv("QDRANT_COLLECTION") or "stories"
BM25_MODEL = "qdrant/bm25"
# With a reranker, retrieval_check also scores "hybrid+rerank". Set RERANKER_REPO= for none.
RERANKER_REPO = os.getenv("RERANKER_REPO", "ibm-granite/granite-embedding-reranker-english-r2")
# Chunks from the hybrid search that the reranker reorders; the rest keep their order.
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES") or 10)

MAX_TOKENS = 1024  # embedder input limit
# Chunking strategy: "merge" (lines joined up to MIN_CHUNK_TOKENS), "group" (every
# LINES_PER_CHUNK non-empty lines, as in notebooks/data_exploration.ipynb section 9) or
# "recursive" (RecursiveCharacterTextSplitter with CHUNK_CHARS and CHUNK_OVERLAP) or
# "section" ("merge" within each chapter, with the chapter heading on every chunk).
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY") or "section"
MIN_CHUNK_TOKENS = 30  # "merge": a chunk is closed once it reaches this size
LINES_PER_CHUNK = int(os.getenv("LINES_PER_CHUNK") or 3)  # "group"
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS") or 500)  # "recursive"
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP") or 100)  # "recursive"
# Names result files, e.g. "merge", "group2" or "recursive500-100".
CHUNK_LABEL = {
    "group": f"group{LINES_PER_CHUNK}",
    "recursive": f"recursive{CHUNK_CHARS}-{CHUNK_OVERLAP}",
}.get(CHUNK_STRATEGY, CHUNK_STRATEGY)
UPSERT_BATCH = 256
# Store.search adds this many chunks before and after each of the top EXPAND_TOP hits.
EXPAND_TOP = 3
EXPAND_WINDOW = 1

DATASET_REPO = "FareedKhan/1k_stories_100_genre"
DATASET_REVISION = "c13f99d8b59118f63f9f67876e9e67b90578315f"
DATASET_FILE = "1k_stories_100_genre.csv"


def model_name(repo: str) -> str:
    return repo.rstrip("/").split("/")[-1]
