"""Retrieval metrics and latency of the API's own search, on the task 1 test set.

Runs in the ingest container, with qdrant, embed and rerank up:
  docker compose --profile tools run --rm ingest python /bench/retrieval.py
Writes bench/results/retrieval_api.json.
"""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/eval")

from retrieval_check import CHUNK_POOL, metrics_at, test_set_queries  # noqa: E402

from story_api.config import get_settings  # noqa: E402
from story_api.vectordb import build_store  # noqa: E402

RESULTS = Path("/bench/results")


async def evaluate() -> dict:
    queries = test_set_queries()
    store = build_store(get_settings())
    await store.search(queries[0]["query"], 5)  # warm-up
    millis: list[float] = []
    scores = {f"{m}@{k}": [] for m in ("hit", "ndcg") for k in (1, 3, 5, 10)}
    for q in queries:
        ranked = await store.rank(q["query"], CHUNK_POOL)
        stories = list(dict.fromkeys(c.story_id for c in ranked))
        for k in (1, 3, 5, 10):
            found = metrics_at(stories, q["story_ids"], k)
            scores[f"hit@{k}"].append(found["hit"])
            scores[f"ndcg@{k}"].append(found["ndcg"])
        start = time.perf_counter()
        await store.search(q["query"], 5)
        millis.append((time.perf_counter() - start) * 1000)
    await store.close()
    millis.sort()
    return {
        "queries": len(queries),
        **{name: round(statistics.fmean(values), 3) for name, values in scores.items()},
        "search_ms_mean": round(statistics.fmean(millis), 1),
        "search_ms_p50": round(statistics.median(millis), 1),
        "search_ms_p95": round(millis[int(0.95 * len(millis) + 0.5) - 1], 1),
    }


def main() -> None:
    summary = asyncio.run(evaluate())
    name = "retrieval_api" if get_settings().reranker_url else "retrieval_api_no_rerank"
    (RESULTS / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
