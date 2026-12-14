"""The classifier must send exactly the training prompt, with the adapter and grammar on."""

from typing import Any

from story_api.services.classify_service import ClassifierConfig, ClassifyService, grammar


class FakeLLM:
    async def truncate(self, text: str, max_tokens: int) -> str:
        return text[:max_tokens]

    async def complete(self, messages: Any, **options: Any) -> tuple[str, float]:
        self.messages, self.options = messages, options
        return "War Comedy", 0.5


async def test_prompt_adapter_and_grammar() -> None:
    llm = FakeLLM()
    config = ClassifierConfig("system", "Story:\n{story}\n\nGenre:", 4, ["War", "War Comedy"])
    result = await ClassifyService(llm, config).classify("  abcdef")  # type: ignore[arg-type]

    assert (result.genre, result.confidence) == ("War Comedy", 0.5)
    assert llm.messages == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Story:\n  ab\n\nGenre:"},
    ]
    assert llm.options["adapter"] == "classifier"
    assert llm.options["grammar"] == grammar(config.genres) == 'root ::= "War" | "War Comedy"'
