"""Tool contract and registry. Add a tool = write a `Tool` subclass and list it in
`tools/__init__.py`. Nothing else changes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..vectordb import Chunk


@dataclass(slots=True)
class ToolResult:
    text: str
    sources: list[Chunk] = field(default_factory=list)


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments
    required: tuple[str, ...] = ()

    @abstractmethod
    async def run(self, **kwargs: Any) -> ToolResult: ...

    def spec(self) -> dict[str, Any]:
        """OpenAI tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": list(self.required),
                },
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    async def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"Unknown tool: {name}.")
        try:
            return await tool.run(**arguments)
        except (TypeError, ValueError) as error:  # bad or missing arguments
            return ToolResult(f"Invalid arguments: {error}")
