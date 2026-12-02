"""Genre classification with the LoRA adapter, output constrained to the genre list."""

import json
from pathlib import Path

from ..config import Settings
from ..llm import LLMClient
from ..prompts import render


def load_genres(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))


class ClassifyService:
    def __init__(self, llm: LLMClient, genres: list[str], settings: Settings) -> None:
        self._llm, self._genres, self._s = llm, genres, settings
        self._schema = {
            "type": "object",
            "properties": {"genre": {"type": "string", "enum": genres}},
            "required": ["genre"],
        }

    async def classify(self, story: str) -> str:
        messages = [
            {"role": "system", "content": render("classify_system")},
            {
                "role": "user",
                "content": render("classify_user", story=story[: self._s.classify_max_story_chars]),
            },
        ]
        raw = await self._llm.complete(
            messages, adapter="classifier", json_schema=self._schema, max_tokens=24
        )
        return json.loads(raw)["genre"]
