"""Loads the stories into Qdrant: dataset -> chunks -> embeddings -> collection.

**Deletes and rebuilds the collection** (use --keep to add to the existing one). Needs a
running Qdrant. The vector size is read from the embedding model.

Usage (from task1_chatbot):
  uv run --group eval --env-file .env python eval/upsert.py
"""

import argparse

from tqdm.auto import tqdm

from chunking import build_chunks, embedding_text
from config import COLLECTION, EMBEDDER_REPO, MAX_TOKENS
from dataset import load_dataset
from embedding import Embedder
from store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--keep", action="store_true", help="do not delete the collection first")
    keep = parser.parse_args().keep

    df = load_dataset()
    embedder = Embedder()
    rows = build_chunks(df, embedder.count_tokens)
    longest = max(embedder.count_tokens(embedding_text(r)) for r in rows)
    assert longest + 2 <= MAX_TOKENS, f"a chunk would be truncated ({longest} tokens)"
    print(f"{len(df)} stories -> {len(rows)} chunks (longest {longest} tokens)")

    store = Store(embedder)
    if not keep:
        store.recreate(dim=len(embedder.embed_query("vector size")))
    store.upsert(rows, progress=tqdm)

    chunks, stories = store.count()
    print(f"{COLLECTION} ({EMBEDDER_REPO}): {chunks} chunks, {stories} stories")
    assert chunks == len(rows) and stories == len(df), "ingestion is incomplete"


if __name__ == "__main__":
    main()
