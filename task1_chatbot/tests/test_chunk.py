from chatbot.ingest.chunk import chunk_story, embed_text
from chatbot.text import normalize


def words(text: str) -> int:
    return len(text.split())


LONG_A = "alpha " * 40
LONG_B = "beta " * 40


def run(story: str) -> list[str]:
    return chunk_story(story, count_tokens=words, min_tokens=30)


def test_splits_on_newlines_and_drops_blank_lines():
    assert run(f"{LONG_A}\n\n    {LONG_B}") == [LONG_A.strip(), LONG_B.strip()]


def test_short_heading_merges_into_next_paragraph():
    assert run(f"Chapter 1\n{LONG_A}") == [f"Chapter 1\n{LONG_A.strip()}"]


def test_consecutive_short_lines_accumulate_until_minimum():
    verse = "\n".join(["one two three four five"] * 12)
    chunks = run(verse)
    assert [words(c) for c in chunks] == [30, 30]


def test_trailing_short_line_merges_into_previous():
    assert run(f"{LONG_A}\nThe End") == [f"{LONG_A.strip()}\nThe End"]


def test_story_shorter_than_minimum_is_one_chunk():
    assert run("tiny\nstory") == ["tiny\nstory"]


def test_empty_story_has_no_chunks():
    assert run(" \n\n ") == []


def test_no_text_is_lost():
    story = f"Title line\n{LONG_A}\nshort\n{LONG_B}\nThe End"
    assert " ".join(run(story)).split() == story.split()


def test_embed_text_prefixes_title_and_genre():
    assert embed_text("My Tale", "Horror", "body") == "Title: My Tale\nGenre: Horror\nbody"


def test_normalize_ignores_case_and_spacing():
    assert normalize("  The  Lost Kingdom ") == "the lost kingdom"
