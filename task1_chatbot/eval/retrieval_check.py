"""Story-level retrieval hit@k for dense, BM25 and hybrid (RRF) search.

Uses `search.py`, a copy of the notebooks' search code, and writes the scores to
eval/<model name>.csv. Needs a running Qdrant that holds the ingested collection.

Usage (from task1_chatbot):
  uv run --group eval --env-file .env python eval/retrieval_check.py
"""

import csv
import json
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from search import EMBEDDER_REPO, MODES, Embedder, Store, model_name

DATASET_REPO = "FareedKhan/1k_stories_100_genre"
DATASET_REVISION = "c13f99d8b59118f63f9f67876e9e67b90578315f"
DATASET_FILE = "1k_stories_100_genre.csv"

KS = (1, 3, 5, 10)
EVAL_DIR = Path(__file__).parent
TEST_SET = EVAL_DIR / "test_set.jsonl"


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


def _score(ranks: list[int | None]) -> dict:
    shares = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in KS}
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return {key: round(value, 3) for key, value in {**shares, f"mrr@{max(KS)}": mrr}.items()}


def evaluate(store: Store, name: str, queries: list[dict]) -> list[dict]:
    """One row per search mode and question type, plus "all" for the whole set.
    A question's rank is that of the first chunk from one of its stories."""
    rows = []
    for mode in MODES:
        ranks: dict[str, list[int | None]] = {"all": []}
        for q in queries:
            found = [c.story_id for c in store.rank(q["query"], max(KS), mode)]
            rank = next((n for n, i in enumerate(found, 1) if i in q["story_ids"]), None)
            ranks["all"].append(rank)
            ranks.setdefault(q["type"], []).append(rank)
        for kind, values in ranks.items():
            row = {"set": name, "type": kind, "mode": mode, "queries": len(values)}
            rows.append({**row, **_score(values)})
    return rows


def print_table(rows: list[dict]) -> None:
    print(pd.DataFrame(rows).to_string(index=False))


def write_csv(rows: list[dict], model: str, folder: Path = EVAL_DIR) -> Path:
    path = folder / f"{model_name(model)}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model", *rows[0]])
        writer.writeheader()
        writer.writerows({"model": model, **row} for row in rows)
    return path


def load_dataset() -> pd.DataFrame:
    path = hf_hub_download(
        DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION
    )
    return pd.read_csv(path)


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
    run(Store(Embedder()), load_dataset())


if __name__ == "__main__":
    main()
