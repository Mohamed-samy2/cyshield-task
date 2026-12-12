"""Story-level retrieval metrics for dense, BM25 and hybrid (RRF) search: hit@k,
recall@k, precision@k, nDCG@k, MRR, query latency and index size.

Uses the pipeline files in this folder (`store.py`, `embedding.py`) and writes the scores to
eval/results/<model name>__<chunking>.csv. Needs a running Qdrant with the collection loaded.

Usage (from task1_chatbot):
  uv run --group eval --env-file .env python eval/retrieval_check.py
"""

import csv
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import pandas as pd

from config import CHUNK_LABEL, EMBEDDER_REPO, RERANK_CANDIDATES, RERANKER_REPO, model_name
from dataset import load_dataset
from embedding import Embedder
from store import Store

KS = (1, 3, 5, 10)
# Chunks fetched per query. Neighbouring chunks of one story are merged, so this is
# larger than max(KS) to still leave that many distinct stories.
CHUNK_POOL = 50
EVAL_DIR = Path(__file__).parent
TEST_SET = EVAL_DIR / "test_set.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


def test_set_queries(path: Path = TEST_SET) -> list[dict]:
    """The test set questions that name at least one story to be found. The others
    (all genre and most unanswerable ones) cannot be scored for retrieval."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return [
        {"type": r["type"], "query": r["question"], "story_ids": r["gold_story_ids"]}
        for r in rows
        if r["gold_story_ids"]
    ]


def sentence_queries(df: pd.DataFrame, n: int = 200, seed: int = 42) -> list[dict]:
    """One sentence taken from the middle of a random story. Wording is copied from
    the text, so this is an optimistic sanity check, not a realistic benchmark."""
    rng = random.Random(seed)
    out = []
    for row in df.sample(n, random_state=seed).itertuples():
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", row.story) if 12 <= len(s.split()) <= 40]
        if sentences:
            middle = sentences[len(sentences) // 4 : 3 * len(sentences) // 4 + 1]
            query = rng.choice(middle).strip()
            out.append({"type": "sentence", "query": query, "story_ids": [int(row.id)]})
    return out


def top_stories(store: Store, query: str, mode: str) -> list[int]:
    """Story ids in rank order, each story once, at the position of its best chunk."""
    stories = dict.fromkeys(c.story_id for c in store.rank(query, CHUNK_POOL, mode))
    return list(stories)[: max(KS)]


def metrics_at(found: list[int], gold: list[int], k: int) -> dict[str, float]:
    """Binary relevance: a story is relevant if it is one of the question's gold stories."""
    relevant = [i in gold for i in found[:k]]
    hits = sum(relevant)
    dcg = sum(1 / math.log2(n + 1) for n, rel in enumerate(relevant, 1) if rel)
    ideal = sum(1 / math.log2(n + 1) for n in range(1, min(len(gold), k) + 1))
    return {
        "hit": float(hits > 0),
        "recall": hits / len(gold),
        "precision": hits / k,
        "ndcg": dcg / ideal,
    }


def _score(results: list[tuple[list[int], list[int], float]]) -> dict:
    """Averages over (found story ids, gold story ids, seconds) per question."""
    row: dict[str, float] = {}
    for k in KS:
        per_query = [metrics_at(found, gold, k) for found, gold, _ in results]
        for name in ("hit", "recall", "precision", "ndcg"):
            row[f"{name}@{k}"] = statistics.fmean(m[name] for m in per_query)
    reciprocal = []
    for found, gold, _ in results:
        rank = next((n for n, i in enumerate(found, 1) if i in gold), None)
        reciprocal.append(1 / rank if rank else 0)
    row[f"mrr@{max(KS)}"] = statistics.fmean(reciprocal)
    millis = sorted(seconds * 1000 for *_, seconds in results)
    row["latency_ms_mean"] = statistics.fmean(millis)
    row["latency_ms_p95"] = millis[min(len(millis) - 1, math.ceil(0.95 * len(millis)) - 1)]
    return {key: round(value, 3) for key, value in row.items()}


def evaluate(store: Store, name: str, queries: list[dict]) -> list[dict]:
    """One row per search mode and question type, plus "all" for the whole set.
    Chunks are merged into stories before scoring. Latency covers query embedding
    and the Qdrant search, and the first query of a mode is a warm-up that is not
    counted. The index columns describe the whole collection, not the mode."""
    index = store.index_info()
    rows = []
    for mode in store.modes:
        top_stories(store, queries[0]["query"], mode)
        results: dict[str, list] = {"all": []}
        for q in queries:
            start = time.perf_counter()
            found = top_stories(store, q["query"], mode)
            result = (found, q["story_ids"], time.perf_counter() - start)
            results["all"].append(result)
            results.setdefault(q["type"], []).append(result)
        for kind, values in results.items():
            row = {"set": name, "type": kind, "mode": mode, "queries": len(values)}
            rows.append({**row, **_score(values), **index})
    return rows


def print_table(rows: list[dict]) -> None:
    print(pd.DataFrame(rows).to_string(index=False))


def write_csv(rows: list[dict], model: str, folder: Path = RESULTS_DIR) -> Path:
    rerank = f"__{model_name(RERANKER_REPO)}-top{RERANK_CANDIDATES}" if RERANKER_REPO else ""
    path = folder / f"{model_name(model)}__{CHUNK_LABEL}{rerank}.csv"
    folder.mkdir(exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model", *rows[0]])
        writer.writeheader()
        writer.writerows({"model": model, **row} for row in rows)
    return path


def run(store: Store, df: pd.DataFrame, model: str = EMBEDDER_REPO) -> Path:
    """Scores both question sets, checks title lookup and writes the CSV."""
    rows = evaluate(store, "test_set", test_set_queries())
    rows += evaluate(store, "copied_sentences", sentence_queries(df))
    print_table(rows)

    found = sum(
        any(c.story_id == row.id for c in store.by_title(row.title.upper()))
        for row in df.itertuples()
    )
    print(f"\nExact title filter (case-insensitive): {found}/{len(df)} stories")
    path = write_csv(rows, model)
    print(f"Scores written to {path}")
    return path


def main() -> None:
    reranker = None
    if RERANKER_REPO:
        from rerank import Reranker

        reranker = Reranker()
    run(Store(Embedder(), reranker=reranker), load_dataset())


if __name__ == "__main__":
    main()
