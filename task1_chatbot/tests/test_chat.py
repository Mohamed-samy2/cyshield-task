import asyncio

from langchain_core.messages import ToolMessage

from chatbot.api import chat
from chatbot.api.router import SEMANTIC, Route
from chatbot.api.sessions import History, Turn
from fakes import FakeLlm, calls, fake_tools, says

FOLLOW_UP = History([Turn("q", "a")], [(7, "Seven")])


def run(llm, tools, history=None, route=SEMANTIC):
    async def collect():
        turn = chat.run_turn(llm, tools, history or History(), route, "question?")
        return [event async for event in turn]

    events = asyncio.run(collect())
    assert events[-1][0] == "done"
    shown = "".join(data["text"] for name, data in events if name == "token")
    return events[-1][1], shown


def test_routed_lookup_runs_before_the_model():
    log, llm = [], FakeLlm(says("Seven is scary."))
    answer, _ = run(llm, fake_tools(log), route=Route("id", 7))
    assert log == [("get_story", {"story_id": 7})]
    assert isinstance(llm.seen[0][0][-1], ToolMessage)
    assert answer.route == "id" and answer.grounded
    assert [s.story_id for s in answer.sources] == [7], "only the cited story"


def test_model_chosen_tools_are_executed():
    log, llm = [], FakeLlm(calls("search_stories"), says("In Eight, yes."))
    answer, shown = run(llm, fake_tools(log))
    assert log == [("search_stories", {"query": "x"})]
    assert [s.story_id for s in answer.sources] == [8]
    assert shown == "In Eight, yes."


def test_first_answer_without_a_lookup_triggers_a_search():
    log, llm = [], FakeLlm(says("From memory."), says("From Seven."))
    answer, shown = run(llm, fake_tools(log))
    assert answer.answer == "From Seven."
    assert log == [("search_stories", {"query": "question?"})]
    assert shown == "From Seven.", "the unverified answer is never streamed"


def test_follow_ups_may_answer_from_history():
    log, llm = [], FakeLlm(says("As I said."))
    answer, _ = run(llm, fake_tools(log), history=FOLLOW_UP)
    assert log == [] and not answer.grounded
    messages = llm.seen[0][0]
    assert "ID 7: Seven" in messages[0].content
    assert len(messages) == 4, "system, past question, past answer, new question"


def test_tool_rounds_are_limited():
    search = [calls("search_stories") for _ in range(3)]
    llm = FakeLlm(*search, says("Done with Seven."))
    run(llm, fake_tools([]))
    assert [offered for _, offered in llm.seen] == [True, True, True, False]


def test_a_missing_id_is_refused_without_calling_the_model():
    llm = FakeLlm()
    answer, _ = run(llm, fake_tools([], empty=True), route=Route("id", 523))
    assert answer.answer.startswith(chat.NOT_FOUND) and "523" in answer.answer
    assert not answer.grounded and llm.seen == []


def test_refusals_cite_no_sources():
    llm = FakeLlm(says(f"{chat.NOT_FOUND} No dragons."))
    answer, _ = run(llm, fake_tools([]), route=Route("id", 1))
    assert not answer.grounded and answer.sources == []


def test_bad_tool_calls_are_reported_back_to_the_model():
    llm = FakeLlm(
        calls("no_such_tool"),
        calls("get_story", '{"story_id": "abc"}'),
        calls("get_story", "not json"),
        says("Nothing in Seven."),
    )
    run(llm, fake_tools([]), history=FOLLOW_UP)
    results = [m.content for m in llm.seen[-1][0] if isinstance(m, ToolMessage)]
    assert results[0].startswith("Unknown tool")
    assert all(r.startswith("Invalid arguments") for r in results[1:]), results


def test_tool_text_is_kept_within_the_budget():
    llm = FakeLlm(calls("search_stories"), says("Seven."))
    run(llm, fake_tools([], text="é" * 20_000), route=Route("id", 7))
    used = sum(len(m.content) for m in llm.seen[1][0] if isinstance(m, ToolMessage))
    assert used < chat.TOOL_BUDGET_CHARS + 100
