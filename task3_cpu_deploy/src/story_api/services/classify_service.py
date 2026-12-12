"""Genre classification with the LoRA adapter.

The prompt, label list and truncation come from the `classifier_config.json` saved next to
the adapter at training time; serving anything else costs accuracy. The output is
constrained to the label list with a GBNF grammar.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from ..llm import LLMClient


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    system_prompt: str
    user_template: str
    max_story_tokens: int
    genres: list[str]


@dataclass(frozen=True, slots=True)
class Prediction:
    genre: str
    confidence: float  # product of the generated tokens' probabilities


def load_classifier_config(path: Path) -> ClassifierConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ClassifierConfig(**{k: data[k] for k in ClassifierConfig.__dataclass_fields__})


def grammar(labels: list[str]) -> str:
    """GBNF that accepts exactly one of the labels."""
    return "root ::= " + " | ".join(json.dumps(label) for label in labels)


class ClassifyService:
    def __init__(self, llm: LLMClient, config: ClassifierConfig) -> None:
        self._llm, self._config = llm, config
        self._grammar = grammar(config.genres)

    async def classify(self, story: str) -> Prediction:
        story = await self._llm.truncate(story, self._config.max_story_tokens)
        messages = [
            {"role": "system", "content": self._config.system_prompt},
            {"role": "user", "content": self._config.user_template.format(story=story)},
        ]
        label, confidence = await self._llm.complete(
            messages, adapter="classifier", grammar=self._grammar, max_tokens=24
        )
        if label not in self._config.genres:
            raise RuntimeError(f"the model returned an unknown genre: {label!r}")
        return Prediction(label, confidence)
