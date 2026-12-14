"""Inputs and the SSE client shared by the benchmark scripts."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).parent / "results"
csv.field_size_limit(sys.maxsize)


def questions() -> list[dict]:
    path = ROOT / "task1_chatbot" / "eval" / "test_set.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_stories() -> list[dict]:
    """The held-out test split of task 2: {id, story, genre}."""
    # Ids are compared as integers: the dataset writes some with leading zeros.
    with (ROOT / "models" / "adapter" / "splits.csv").open() as file:
        test = [int(row["id"]) for row in csv.DictReader(file) if row["split"] == "test"]
    with (ROOT / "data" / "raw" / "1k_stories_100_genre.csv").open(encoding="utf-8") as file:
        stories = {int(row["id"]): row for row in csv.DictReader(file)}
    return [stories[i] for i in test]


def sse_events(lines):
    """(event, data) pairs from the lines of a Server-Sent Events response."""
    event = None
    for line in lines:
        line = line.decode() if isinstance(line, bytes) else line
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: ") and event:
            yield event, json.loads(line[6:])
