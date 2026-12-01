import pytest

from chatbot.api.router import SEMANTIC, Route, Router

router = Router(
    ["The Chronicles of the Cosmic Rift", "The Iron Cogwheel", "Echoes"],
    ["Science Fiction", "Hard Science Fiction", "Adventure", "Horror"],
)


@pytest.mark.parametrize(
    "query",
    [
        "What is the story with ID 523 about?",
        "tell me about story 523",
        "ID: 523",
        "summarize story #523.",
    ],
)
def test_routes_story_ids(query):
    assert router.route(query) == Route("id", 523)


def test_numbers_without_story_or_id_are_not_ids():
    assert router.route("what happens in the year 2250?") == SEMANTIC


@pytest.mark.parametrize(
    "query",
    ['Summarize the story titled "The Iron  Cogwheel"', "who built the iron cogwheel?"],
)
def test_routes_quoted_and_unquoted_titles(query):
    assert router.route(query) == Route("title", "the iron cogwheel")


def test_a_short_title_needs_quotes():
    assert router.route("I heard echoes in a cave story") == SEMANTIC
    assert router.route('summarize "Echoes"') == Route("title", "echoes")


def test_routes_genre_listings_preferring_the_longest_name():
    query = "Tell me about stories in the Science Fiction genre"
    assert router.route(query) == Route("genre", "Science Fiction")
    assert router.route("list hard science fiction stories") == Route(
        "genre", "Hard Science Fiction"
    )


def test_theme_questions_stay_semantic():
    assert router.route("Find me a story about adventure and friendship") == SEMANTIC
