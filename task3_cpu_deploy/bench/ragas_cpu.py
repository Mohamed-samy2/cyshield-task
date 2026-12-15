"""RAGAS scores of the CPU deployment's chat answers (same four metrics as task 1, section 9).

Asks N answerable questions of task1_chatbot/eval/test_set.json (the same number of each type) through
the API, then has the CPU LLM judge them. Runs in a container on the Compose network:

  N=20 bench/ragas_cpu.sh

Differences from task 1: the answers come from the CPU model, and the retrieved contexts are the text of
the stories the answer cites (the API does not return the tool text), cut to TOOL_BUDGET_CHARS.
The judge is the same model that wrote the answers, as in task 1.
"""

import asyncio
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path("/work")
API = os.getenv("API_URL", "http://api:8000")
JUDGE_URL = os.getenv("JUDGE_URL", "http://llama:8080/v1")
N = int(os.getenv("N", "20"))
OUT = Path(os.getenv("OUT", "/out"))
BUDGET = 3000
NOT_FOUND = "I couldn't find that in the stories."
csv.field_size_limit(sys.maxsize)


def pick(rows: list[dict], n: int) -> list[dict]:
    """The same number of questions from every type, chosen with a fixed seed."""
    by_type = defaultdict(list)
    for r in rows:
        if r["type"] != "unanswerable":
            by_type[r["type"]].append(r)
    rng = random.Random(42)
    per = max(1, n // len(by_type))
    chosen = []
    for t in sorted(by_type):
        rng.shuffle(by_type[t])
        chosen += by_type[t][:per]
    return chosen[:n]


def ask(client: httpx.Client, question: str) -> dict:
    """One chat turn. Text written before a tool call is dropped, as the web client does."""
    answer, sources, start, first = "", [], time.perf_counter(), None
    with client.stream("POST", f"{API}/api/chat", json={"question": question, "history": []}) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event:
                data = json.loads(line[6:])
                if event == "tool":
                    answer = ""
                elif event == "token":
                    first = first or time.perf_counter() - start
                    answer += data["text"]
                elif event == "source":
                    sources.append(data["story_id"])
                elif event == "error":
                    raise RuntimeError(data["message"])
    return {"answer": answer.strip(), "sources": sources, "seconds": time.perf_counter() - start}


def main() -> None:
    rows = pick(json.loads((ROOT / "task1_chatbot/eval/test_set.json").read_text()), N)
    with (ROOT / "data/raw/1k_stories_100_genre.csv").open(encoding="utf-8") as f:
        stories = {int(r["id"]): r for r in csv.DictReader(f)}

    samples = []
    with httpx.Client(timeout=900) as client:
        for i, r in enumerate(rows, 1):
            got = ask(client, r["question"])
            texts = []
            for sid in got["sources"]:
                s = stories[sid]
                texts.append(f"Story ID {sid} | Title: {s['title']} | Genre: {s['genre']}\n{s['story']}"[:BUDGET])
            samples.append({
                "user_input": r["question"], "response": got["answer"],
                "retrieved_contexts": texts or [NOT_FOUND], "reference": r["gold_answer"],
                "type": r["type"], "seconds": round(got["seconds"], 1),
                "names_gold_story": any(s in got["sources"] for s in r["gold_story_ids"]),
            })
            print(f"answered {i}/{len(rows)} in {got['seconds']:.0f} s", flush=True)

    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (FactualCorrectness, Faithfulness,
                               LLMContextPrecisionWithReference, LLMContextRecall)
    from ragas.run_config import RunConfig

    judge = LangchainLLMWrapper(ChatOpenAI(model="story-llm", base_url=JUDGE_URL, api_key="x",
                                           temperature=0, max_tokens=1024))
    keys = ("user_input", "response", "retrieved_contexts", "reference")
    result = evaluate(
        EvaluationDataset.from_list([{k: s[k] for k in keys} for s in samples]),
        metrics=[Faithfulness(), LLMContextPrecisionWithReference(), LLMContextRecall(), FactualCorrectness()],
        llm=judge, run_config=RunConfig(timeout=1800, max_workers=1, max_retries=2),
    )
    scores = result.to_pandas()
    metrics = [c for c in scores.columns if c not in keys]
    for k in ("type", "seconds", "names_gold_story"):
        scores[k] = [s[k] for s in samples]
    summary = pd.concat([scores[metrics].mean().rename("all").to_frame().T,
                         scores.groupby("type")[metrics].mean()]).round(3)
    summary["n"] = [len(scores)] + scores.groupby("type").size().tolist()
    print("Unscored per metric:", scores[metrics].isna().sum().to_dict())
    print(summary.to_string())
    print("names a gold story:", int(scores["names_gold_story"].sum()), "of", len(scores))
    scores.to_csv(OUT / "ragas_cpu_scores.csv", index=False)
    summary.to_csv(OUT / "ragas_cpu_summary.csv")


if __name__ == "__main__":
    main()
