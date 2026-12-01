"""Settings. Environment variables override the defaults."""

import os
from pathlib import Path

from dotenv import load_dotenv

# task1_chatbot/.env for runs on the host. Variables already set take precedence.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def env(name: str, default: str) -> str:
    return os.getenv(name) or default


# Folder holding the data/ and models/ directories shared by all tasks: the repository root.
SHARED = Path(env("SHARED_DIR", str(Path(__file__).resolve().parents[3])))

DATASET_REPO = "FareedKhan/1k_stories_100_genre"
DATASET_FILE = "1k_stories_100_genre.csv"
RAW_DIR = SHARED / "data" / "raw"


def model_dir(repo: str) -> Path:
    """models/<model name>, where the name is the part of the repo id after the slash."""
    return SHARED / "models" / repo.rstrip("/").split("/")[-1]


EMBEDDER_REPO = env("EMBEDDER_REPO", "IEITYuan/Yuan-embedding-2.0-en")
EMBEDDER_DIR = model_dir(EMBEDDER_REPO)

_DEFAULT_GGUF_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
GGUF_REPO = env("GGUF_REPO", _DEFAULT_GGUF_REPO)
GGUF_FILE = env("GGUF_FILE", "qwen2.5-3b-instruct-q4_k_m.gguf")
# The pinned commit exists only in the default repo.
GGUF_REVISION = env(
    "GGUF_REVISION",
    "7dabda4d13d513e3e842b20f0d435c732f172cbe" if GGUF_REPO == _DEFAULT_GGUF_REPO else "main",
)
GGUF_DIR = model_dir(GGUF_REPO)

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
