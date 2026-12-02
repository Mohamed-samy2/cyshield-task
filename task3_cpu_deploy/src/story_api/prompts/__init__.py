"""Prompt templates live next to this file as `<name>.md`; edit them without touching code.

Placeholders use `str.format` syntax: {name}. Literal braces are written {{ }}.
"""

from functools import cache
from pathlib import Path

_DIR = Path(__file__).parent


@cache
def _read(name: str) -> str:
    return (_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(name: str, **values: object) -> str:
    return _read(name).format(**values).strip("\n")
