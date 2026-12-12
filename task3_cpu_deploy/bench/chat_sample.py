"""Asks a sample of the test questions through POST /api/chat and saves the answers.

Usage (from task3_cpu_deploy/, stack running):  uv run python bench/chat_sample.py
Writes bench/results/chat_sample.json. The automatic columns are only hints for judging:
`gold_cited` (an expected story is among the sources) and `not_found` (the answer
declined). The verdicts are given by reading the answers.
"""

import argparse
import json
import time

import httpx
from common import RESULTS, questions, sse_events

NOT_FOUND = "I couldn't find that in the stories"
PER_TYPE = {
    "plot": 4, "detail": 4, "middle": 2, "end": 3, "theme": 2, "typo": 2,
    "multi": 1, "title": 2, "id": 2, "genre": 2, "unanswerable": 4,
}  # fmt: skip


def sample() -> list[dict]:
    """The first questions of each type, unanswerable ones spread over the list."""
    rows = questions()
    picked = []
    for kind, count in PER_TYPE.items():
        same = [r for r in rows if r["type"] == kind]
        picked += same[:: max(1, len(same) // count)][:count]
    return picked


def ask(client: httpx.Client, question: str) -> dict:
    out = {"answer": "", "tools": [], "sources": [], "error": None, "ttft_s": None}
    start = time.perf_counter()
    with client.stream("POST", "/api/chat", json={"question": question}) as reply:
        reply.raise_for_status()
        for event, data in sse_events(reply.iter_lines()):
            if event == "token":
                out["ttft_s"] = out["ttft_s"] or round(time.perf_counter() - start, 2)
                out["answer"] += data["text"]
            elif event == "tool":  # text before a tool call is not part of the answer
                out["answer"], out["ttft_s"] = "", None
                out["tools"].append(f"{data['name']}({data['arguments']})")
            elif event == "source":
                out["sources"].append(data["story_id"])
            elif event == "error":
                out["error"] = data["message"]
    out["total_s"] = round(time.perf_counter() - start, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    rows = []
    with httpx.Client(base_url=args.url, timeout=900) as client:
        for q in sample():
            out = ask(client, q["question"])
            gold = q.get("gold_story_ids") or []
            rows.append(
                {
                    "qid": q["qid"],
                    "type": q["type"],
                    "question": q["question"],
                    "gold_answer": q.get("gold_answer"),
                    "gold_story_ids": gold,
                    "gold_cited": bool(set(gold) & set(out["sources"])) if gold else None,
                    "not_found": NOT_FOUND in out["answer"],
                    **out,
                }
            )
            text = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
            (RESULTS / "chat_sample.json").write_text(text, encoding="utf-8")
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
