from chatbot.api.sessions import Sessions, Turn


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def turn(text):
    return Turn(text, "ok")


def test_keeps_history_per_session():
    sessions = Sessions(60)
    session_id, history = sessions.open()
    assert history.turns == []
    sessions.record(session_id, turn("hi"), [(1, "A")])
    same, history = sessions.open(session_id)
    assert same == session_id
    assert history.turns == [turn("hi")]
    assert history.recent_stories == [(1, "A")]


def test_unknown_ids_get_a_server_generated_id():
    assert Sessions(60).open("chosen-by-client")[0] != "chosen-by-client"


def test_idle_sessions_expire():
    clock = Clock()
    sessions = Sessions(60, clock)
    session_id, _ = sessions.open()
    clock.now = 61
    assert sessions.open(session_id)[0] != session_id


def test_old_turns_are_dropped_to_fit_the_budget():
    sessions = Sessions(60)
    session_id, _ = sessions.open()
    for letter in "abc":
        sessions.record(session_id, turn(letter * 2_500), [])
    turns = sessions.open(session_id)[1].turns
    assert [t.user[0] for t in turns] == ["b", "c"]


def test_recent_stories_are_newest_first_unique_and_capped():
    sessions = Sessions(60)
    session_id, _ = sessions.open()
    sessions.record(session_id, turn("a"), [(1, "A"), (2, "B")])
    sessions.record(session_id, turn("b"), [(3, "C"), (1, "A")])
    assert sessions.open(session_id)[1].recent_stories == [(3, "C"), (1, "A"), (2, "B")]
    sessions.record(session_id, turn("c"), [(i, str(i)) for i in range(10, 18)])
    assert len(sessions.open(session_id)[1].recent_stories) == 5


def test_delete_removes_the_session():
    sessions = Sessions(60)
    session_id, _ = sessions.open()
    assert sessions.delete(session_id)
    assert not sessions.delete(session_id)
