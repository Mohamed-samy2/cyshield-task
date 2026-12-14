"""Load test for chat (SSE) and classification.

Run one user class at a time, with a fixed number of requests per concurrency level:

  REQUESTS=12 OFFSET=0 uv run --group bench locust -f bench/locustfile.py ChatUser \
    --headless --host http://127.0.0.1:8000 -u 2 -r 2 --csv bench/results/chat_u2

`chat: first token` is the time until the first token of the final answer (tokens written
before a tool call do not count), `chat: total` until the end of the stream. The requests
carry no history. OFFSET picks a different slice of inputs, so that one level does not profit
from the prompts llama.cpp cached in the previous one.
"""

import itertools
import os
import random
import time

import gevent
from common import questions, sse_events, test_stories
from locust import HttpUser, constant, events, task

REQUESTS = int(os.getenv("REQUESTS", "8"))
OFFSET = int(os.getenv("OFFSET", "0"))

_questions = [q["question"] for q in questions()]
random.Random(42).shuffle(_questions)  # mix the question types
_stories = [s["story"] for s in test_stories()]
_issued = itertools.count()
_finished = itertools.count(1)


class _Bounded(HttpUser):
    abstract = True
    wait_time = constant(0)

    def next_index(self) -> int | None:
        n = next(_issued)
        if n >= REQUESTS:
            gevent.sleep(3600)  # wait for the others; the last one stops the run
            return None
        return OFFSET + n

    def done(self) -> None:
        if next(_finished) >= REQUESTS:
            # From another greenlet: quit() stops the users, including the caller.
            gevent.spawn(self.environment.runner.quit)


def _record(name: str, seconds: float) -> None:
    events.request.fire(
        request_type="SSE",
        name=name,
        response_time=seconds * 1000,
        response_length=0,
        exception=None,
        context={},
    )


class ChatUser(_Bounded):
    @task
    def chat(self) -> None:
        n = self.next_index()
        if n is None:
            return
        start = time.perf_counter()
        first, finished, error = None, False, None
        with self.client.post(
            "/api/chat",
            json={"question": _questions[n % len(_questions)]},
            stream=True,
            name="chat: HTTP headers",
            timeout=900,
            catch_response=True,
        ) as reply:
            if reply.status_code != 200:
                error = f"HTTP {reply.status_code}"
            else:
                for event, data in sse_events(reply.iter_lines()):
                    if event == "token" and first is None:
                        first = time.perf_counter() - start
                    elif event == "tool":
                        first = None
                    elif event == "done":
                        finished = True
                    elif event == "error":
                        error = data["message"]
            if error or not finished:
                reply.failure(error or "stream ended without `done`")
            else:
                reply.success()
                if first is not None:
                    _record("chat: first token", first)
                _record("chat: total", time.perf_counter() - start)
        self.done()


class ClassifyUser(_Bounded):
    @task
    def classify(self) -> None:
        n = self.next_index()
        if n is None:
            return
        story = _stories[n % len(_stories)]
        self.client.post("/api/classify", json={"story": story}, name="classify", timeout=900)
        self.done()
