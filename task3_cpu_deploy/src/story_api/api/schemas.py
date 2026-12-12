from typing import Literal

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=40)


class ClassifyRequest(BaseModel):
    story: str = Field(min_length=1, max_length=50_000)


class ClassifyResponse(BaseModel):
    genre: str
    confidence: float
