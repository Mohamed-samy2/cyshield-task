"""Rules router: recognises questions that clearly name a story ID, a title or a genre,
so the lookup runs without depending on the model to choose the right tool."""

import re
from dataclasses import dataclass

from chatbot.text import normalize

_FILLER = {"with", "the", "id", "number", "no", "of", "is"}


@dataclass(frozen=True)
class Route:
    name: str  # "id", "title", "genre" or "semantic" (the model decides)
    value: int | str | None = None


SEMANTIC = Route("semantic")


def _story_id(message: str) -> int | None:
    words = [w for w in re.split(r"[\s:#=,?!.]+", message.casefold()) if w]
    for i, word in enumerate(words):
        if word not in ("id", "story"):
            continue
        # Allow filler such as "story with the ID number 523".
        following = next((w for w in words[i + 1 :] if w not in _FILLER), "")
        if following.isascii() and following.isdigit():
            return int(following)
    return None


def _contains_phrase(text: str, phrase: str) -> bool:
    """True when `phrase` occurs in `text` on word boundaries."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


class Router:
    def __init__(self, titles: list[str], genres: list[str]) -> None:
        # Longest first, so the most specific name wins.
        self._titles = sorted({normalize(t) for t in titles}, key=lambda t: (-len(t), t))
        self._genres = sorted(((normalize(g), g) for g in genres), key=lambda g: (-len(g[0]), g[0]))

    def route(self, message: str) -> Route:
        story_id = _story_id(message)
        if story_id is not None:
            return Route("id", story_id)
        text = normalize(message)
        quoted = re.sub("[“”]", '"', message).split('"')[1::2]
        for title in map(normalize, quoted):
            if title in self._titles:
                return Route("title", title)
        # Unquoted titles need at least three words, so ordinary phrases are not mistaken.
        for title in self._titles:
            if len(title.split()) >= 3 and _contains_phrase(text, title):
                return Route("title", title)
        # A genre name alone is not enough: "a story about adventure" is a theme search.
        for genre, original in self._genres:
            listing = (
                f"{genre} genre",
                f"genre {genre}",
                f"{genre} stories",
                f"stories in {genre}",
                f"stories in the {genre}",
            )
            if any(_contains_phrase(text, phrase) for phrase in listing):
                return Route("genre", original)
        return SEMANTIC
