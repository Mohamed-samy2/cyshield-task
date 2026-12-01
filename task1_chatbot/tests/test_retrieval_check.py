import csv
import importlib.util
import json
from pathlib import Path

from chatbot.search import Chunk

SCRIPT = Path(__file__).parents[1] / "eval" / "retrieval_check.py"
spec = importlib.util.spec_from_file_location("retrieval_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class FakeStore:
    def rank(self, query, limit, mode):
        return [[Chunk(i, "", "", 0, "")] for i in (1, 2, 3)]


def test_test_set_queries_skip_questions_without_a_gold_story(tmp_path):
    path = tmp_path / "set.jsonl"
    rows = [
        {"type": "plot", "question": "a", "gold_story_ids": [2]},
        {"type": "genre", "question": "b", "gold_story_ids": []},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert check.test_set_queries(path) == [{"type": "plot", "query": "a", "story_ids": [2]}]
    assert len(check.test_set_queries(check.TEST_SET)) == 52


def test_scores_are_reported_per_type_and_overall():
    queries = [
        {"type": "plot", "query": "a", "story_ids": [9, 2]},
        {"type": "title", "query": "b", "story_ids": [9]},
    ]
    rows = check.evaluate(FakeStore(), "test_set", queries)
    found = {(r["type"], r["mode"]): r for r in rows}
    assert found["plot", "dense"]["hit@1"] == 0 and found["plot", "dense"]["mrr@10"] == 0.5
    assert found["all", "hybrid"]["queries"] == 2 and found["all", "hybrid"]["hit@3"] == 0.5


def test_csv_is_named_after_the_model(tmp_path):
    rows = check.evaluate(FakeStore(), "test_set", [{"type": "id", "query": "a", "story_ids": [1]}])
    path = check.write_csv(rows, "org/model-v1.5", tmp_path)
    assert path == tmp_path / "model-v1.5.csv"
    saved = list(csv.DictReader(path.open()))
    assert saved[0]["model"] == "org/model-v1.5" and len(saved) == len(rows)
