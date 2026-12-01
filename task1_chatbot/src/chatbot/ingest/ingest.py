"""Chunk every story, embed it and load it into Qdrant (dense + BM25).

Usage (from task1_chatbot):  uv run python -m chatbot.ingest.ingest [--recreate]
"""

import argparse
import time
import uuid

import pandas as pd
from qdrant_client import QdrantClient, models

from chatbot.config import (
    BM25_MODEL,
    COLLECTION,
    DATASET_FILE,
    MAX_TOKENS,
    QDRANT_URL,
    RAW_DIR,
)
from chatbot.embedder import Embedder
from chatbot.ingest.chunk import chunk_story, embed_text
from chatbot.text import normalize

UPSERT_BATCH = 256


def build_chunks(df: pd.DataFrame, embedder: Embedder) -> list[dict]:
    rows = []
    for story in df.itertuples():
        for idx, text in enumerate(chunk_story(story.story, embedder.count_tokens)):
            rows.append(
                {
                    "story_id": int(story.id),
                    "title": story.title,
                    "title_norm": normalize(story.title),
                    "genre": story.genre,
                    "chunk_idx": idx,
                    "text": text,
                }
            )
    return rows


def create_collection(client: QdrantClient, dim: int) -> None:
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field, schema in (
        ("story_id", models.PayloadSchemaType.INTEGER),
        ("title_norm", models.PayloadSchemaType.KEYWORD),
        ("genre", models.PayloadSchemaType.KEYWORD),
        ("chunk_idx", models.PayloadSchemaType.INTEGER),
    ):
        client.create_payload_index(COLLECTION, field, schema)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = parser.parse_args()

    client = QdrantClient(url=QDRANT_URL, cloud_inference=True, timeout=120)
    if client.collection_exists(COLLECTION):
        if not args.recreate:
            raise SystemExit(f"collection '{COLLECTION}' exists; pass --recreate to rebuild it")
        client.delete_collection(COLLECTION)

    df = pd.read_csv(RAW_DIR / DATASET_FILE)
    assert df["id"].is_unique, "story ids must be unique"
    embedder = Embedder()
    rows = build_chunks(df, embedder)
    texts = [embed_text(r["title"], r["genre"], r["text"]) for r in rows]
    longest = max(embedder.count_tokens(t) for t in texts)
    assert longest + 2 <= MAX_TOKENS, f"a chunk would be truncated ({longest} tokens)"
    average_words = sum(len(t.split()) for t in texts) / len(texts)
    print(f"{len(df)} stories -> {len(rows)} chunks (longest {longest} tokens)")

    started = time.time()
    create_collection(client, len(embedder.embed_query("vector size")))
    for start in range(0, len(rows), UPSERT_BATCH):
        batch = rows[start : start + UPSERT_BATCH]
        batch_texts = texts[start : start + UPSERT_BATCH]
        dense = embedder.embed_passages(batch_texts)
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['story_id']}:{r['chunk_idx']}")),
                    vector={
                        "dense": vector.tolist(),
                        "bm25": models.Document(
                            text=text, model=BM25_MODEL, options={"avg_len": average_words}
                        ),
                    },
                    payload=r,
                )
                for r, text, vector in zip(batch, batch_texts, dense, strict=True)
            ],
            wait=True,
        )
        print(f"\r{start + len(batch)}/{len(rows)}", end="", flush=True)

    stored = client.count(COLLECTION, exact=True).count
    stories = client.facet(COLLECTION, "story_id", limit=len(df) + 10, exact=True).hits
    print(f"\nstored {stored} points, {len(stories)} stories, {time.time() - started:.0f}s")
    assert stored == len(rows) and len(stories) == len(df), "ingestion is incomplete"


if __name__ == "__main__":
    main()
