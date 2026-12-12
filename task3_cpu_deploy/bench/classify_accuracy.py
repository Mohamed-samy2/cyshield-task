"""Classifies the 100 held-out test stories through POST /api/classify.

Usage (from task3_cpu_deploy/, stack running):  uv run python bench/classify_accuracy.py
Writes bench/results/classify_test.csv and classify_test.json. `reference` is what the GPU
training run predicted for the same story (models/adapter/test_predictions.csv).
"""

import argparse
import csv
import json
import statistics
import time

import httpx
from common import RESULTS, ROOT, test_stories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    with (ROOT / "models" / "adapter" / "test_predictions.csv").open() as file:
        reference = {int(row["id"]): row["raw_output"] for row in csv.DictReader(file)}

    RESULTS.mkdir(exist_ok=True)
    rows = []
    stories = test_stories()[: args.limit]
    with (
        httpx.Client(base_url=args.url, timeout=900) as client,
        (RESULTS / "classify_test.csv").open("w", newline="") as file,
    ):
        writer = None
        for n, story in enumerate(stories, 1):
            start = time.perf_counter()
            reply = client.post("/api/classify", json={"story": story["story"]})
            seconds = time.perf_counter() - start
            reply.raise_for_status()
            row = {
                "id": story["id"],
                "genre": story["genre"],
                "prediction": reply.json()["genre"],
                "reference": reference[int(story["id"])],
                "confidence": round(reply.json()["confidence"], 4),
                "seconds": round(seconds, 2),
            }
            rows.append(row)
            writer = writer or csv.DictWriter(file, fieldnames=list(row))
            if n == 1:
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(n, row, flush=True)

    seconds = sorted(r["seconds"] for r in rows)
    summary = {
        "stories": len(rows),
        "accuracy": statistics.fmean(r["prediction"] == r["genre"] for r in rows),
        "reference_accuracy": statistics.fmean(r["reference"] == r["genre"] for r in rows),
        "agreement_with_reference": statistics.fmean(
            r["prediction"] == r["reference"] for r in rows
        ),
        "seconds_p50": statistics.median(seconds),
        "seconds_p95": seconds[max(0, int(0.95 * len(seconds) + 0.5) - 1)],
    }
    (RESULTS / "classify_test.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
