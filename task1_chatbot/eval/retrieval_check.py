"""Story-level retrieval hit@k for dense, BM25 and hybrid (RRF) search.

Usage (repo root):  .venv/bin/python task1_chatbot/eval/retrieval_check.py
"""

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))

from chunk import normalize_title  # noqa: E402
from config import (  # noqa: E402
    BM25_MODEL,
    COLLECTION,
    DATASET_FILE,
    QDRANT_URL,
    RAW_DIR,
)
from embedder import Embedder  # noqa: E402

KS = (1, 3, 5, 10)
MODES = ("dense", "bm25", "hybrid")


def search(client, embedder, query: str, mode: str, limit: int = 10) -> list[int]:
    """Ranked story ids (one entry per story)."""
    dense = embedder.embed_query(query).tolist()
    sparse = models.Document(text=query, model=BM25_MODEL)
    if mode == "hybrid":
        args = {
            "prefetch": [
                models.Prefetch(query=dense, using="dense", limit=100),
                models.Prefetch(query=sparse, using="bm25", limit=100),
            ],
            "query": models.FusionQuery(fusion=models.Fusion.RRF),
        }
    else:
        args = {"query": dense if mode == "dense" else sparse, "using": mode}
    result = client.query_points_groups(
        COLLECTION, group_by="story_id", limit=limit, group_size=1, with_payload=False, **args
    )
    return [int(group.id) for group in result.groups]


def sentence_queries(df: pd.DataFrame, n: int = 200, seed: int = 42) -> list[dict]:
    """One sentence taken from the middle of a random story. Wording is copied from
    the text, so this is an optimistic sanity check, not a realistic benchmark."""
    rng = random.Random(seed)
    out = []
    for row in df.sample(n, random_state=seed).itertuples():
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", row.story) if 12 <= len(s.split()) <= 40]
        if sentences:
            middle = sentences[len(sentences) // 4 : 3 * len(sentences) // 4 + 1]
            out.append({"query": rng.choice(middle).strip(), "story_id": int(row.id)})
    return out


def evaluate(client, embedder, name: str, queries: list[dict]) -> None:
    print(f"\n{name} ({len(queries)} queries)")
    print("mode    " + "".join(f"hit@{k:<5}" for k in KS) + "MRR@10")
    for mode in MODES:
        ranks = []
        for q in queries:
            found = search(client, embedder, q["query"], mode)
            ranks.append(found.index(q["story_id"]) + 1 if q["story_id"] in found else None)
        shares = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in KS]
        hits = "".join(f"{share:<9.3f}" for share in shares)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"{mode:<8}{hits}{mrr:.3f}")


def main() -> None:
    client = QdrantClient(url=QDRANT_URL, cloud_inference=True, timeout=60)
    embedder = Embedder()
    df = pd.read_csv(RAW_DIR / DATASET_FILE)
    lines = (Path(__file__).parent / "retrieval_queries.jsonl").read_text().splitlines()
    evaluate(client, embedder, "Paraphrased questions", [json.loads(x) for x in lines if x])
    evaluate(client, embedder, "Copied sentences", sentence_queries(df))

    found = 0
    for row in df.itertuples():
        points, _ = client.scroll(
            COLLECTION,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="title_norm",
                        match=models.MatchValue(value=normalize_title(row.title.upper())),
                    ),
                    models.FieldCondition(
                        key="story_id", match=models.MatchValue(value=int(row.id))
                    ),
                ]
            ),
            limit=1,
        )
        found += bool(points)
    print(f"\nExact title filter (case-insensitive): {found}/{len(df)} stories")


if __name__ == "__main__":
    main()
