"""Events the chat service yields. The API layer turns each into one SSE message."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ToolStarted:
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class Token:
    text: str


@dataclass(frozen=True, slots=True)
class Source:
    story_id: int
    title: str


@dataclass(frozen=True, slots=True)
class Done:
    sources: tuple[Source, ...]


ChatEvent = ToolStarted | Token | Source | Done
