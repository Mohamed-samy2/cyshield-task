import json

from fastapi.testclient import TestClient

from chatbot.api.app import Services, create_app
from chatbot.api.sessions import Sessions
from fakes import FakeLlm, calls, fake_tools, says


def client(llm, healthy=True):
    async def health():
        return healthy, True

    services = Services(llm, fake_tools([]), Sessions(60), health)
    return TestClient(create_app(services))


def read_seven():
    return calls("get_story", '{"story_id": 7}')


def test_chat_returns_the_contract_shape_and_keeps_the_session():
    llm = FakeLlm(read_seven(), says("In Seven."), says("Still Seven."))
    with client(llm) as api:
        first = api.post("/chat", json={"query": "story 7"}).json()
        assert set(first) == {"session_id", "answer", "sources", "grounded"}
        assert first["sources"][0]["story_id"] == 7
        again = {"query": "and then?", "session_id": first["session_id"]}
        assert api.post("/chat", json=again).json()["session_id"] == first["session_id"]
    assert any(m.content == "In Seven." for m in llm.seen[-1][0])


def test_streaming_sends_tool_token_and_done_events():
    with client(FakeLlm(read_seven(), says("In Seven."))) as api:
        body = api.post("/chat", json={"query": "story 7", "stream": True}).text
    events = [block.split("\n") for block in body.strip().split("\n\n")]
    assert [e[0] for e in events] == ["event: tool", "event: token", "event: done"]
    assert json.loads(events[-1][1].removeprefix("data: "))["answer"] == "In Seven."


def test_invalid_requests_are_rejected():
    with client(FakeLlm()) as api:
        for body in ({}, {"query": "  "}, {"query": "x" * 2001}):
            assert api.post("/chat", json=body).status_code == 400
        assert api.post("/chat", content="nonsense").status_code == 400


def test_model_failure_is_a_503_without_internal_details():
    with client(FakeLlm()) as api:  # any model call fails
        response = api.post("/chat", json={"query": "story 7"})
        assert response.status_code == 503 and "assert" not in response.text
        stream = api.post("/chat", json={"query": "story 7", "stream": True}).text
    assert "event: error" in stream


def test_sessions_health_and_page():
    with client(FakeLlm(), healthy=False) as api:
        assert api.delete("/sessions/unknown").status_code == 404
        assert api.get("/health").json() == {"status": "degraded", "llm": False, "qdrant": True}
        assert "Story Chat" in api.get("/").text
