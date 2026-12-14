"""LLM factory: the only place that knows which backend is used."""

from ..config import Settings
from .base import Completed, LLMClient, Message, StreamEvent, TextDelta, ToolCall
from .llama_cpp import LlamaCppClient

__all__ = ["Completed", "LLMClient", "Message", "StreamEvent", "TextDelta", "ToolCall", "build_llm"]


def build_llm(settings: Settings) -> LLMClient:
    return LlamaCppClient(settings)
