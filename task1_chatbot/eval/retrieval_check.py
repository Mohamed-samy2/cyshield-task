"""Story-level retrieval hit@k for dense, BM25 and hybrid (RRF) search.

Uses the same search code as the chat API (`src/chatbot/search.py`).

Usage (from task1_chatbot):  uv run python eval/retrieval_check.py
"""

import json
import random
import re
from pathlib import Path

import pandas as pd

from chatbot.config import DATASET_FILE, RAW_DIR
from chatbot.embedder import Embedder
from chatbot.search import MODES, Store

KS = (1, 3, 5, 10)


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


def evaluate(store: Store, name: str, queries: list[dict]) -> None:
    print(f"\n{name} ({len(queries)} queries)")
    print("mode    " + "".join(f"hit@{k:<5}" for k in KS) + "MRR@10")
    for mode in MODES:
        ranks = []
        for q in queries:
            found = [g[0].story_id for g in store.rank(q["query"], max(KS), mode)]
            ranks.append(found.index(q["story_id"]) + 1 if q["story_id"] in found else None)
        shares = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in KS]
        hits = "".join(f"{share:<9.3f}" for share in shares)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"{mode:<8}{hits}{mrr:.3f}")


def main() -> None:
    store = Store(Embedder())
    df = pd.read_csv(RAW_DIR / DATASET_FILE)
    lines = (Path(__file__).parent / "retrieval_queries.jsonl").read_text().splitlines()
    evaluate(store, "Paraphrased questions", [json.loads(x) for x in lines if x])
    evaluate(store, "Copied sentences", sentence_queries(df))

    found = sum(
        any(c.story_id == row.id for c in store.by_title(row.title.upper()))
        for row in df.itertuples()
    )
    print(f"\nExact title filter (case-insensitive): {found}/{len(df)} stories")


if __name__ == "__main__":
    main()
