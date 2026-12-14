"""All settings in one place. Override with environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (llama.cpp server, OpenAI-compatible)
    llm_base_url: str = "http://localhost:8080/v1"
    llm_model: str = "story-llm"
    llm_max_tokens: int = Field(512, gt=0)
    llm_temperature: float = Field(0.0, ge=0)
    llm_lora_id: int = 0

    # Vector DB and retrieval (the task 1 decisions, with a CPU-sized embedder)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "stories"
    # llama.cpp servers for the embedder and the reranker
    embedder_url: str = "http://localhost:8081"
    reranker_url: str = "http://localhost:8082"
    query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Chat behaviour
    max_tool_rounds: int = Field(3, ge=0)
    tool_budget_chars: int = Field(8_000, gt=0)
    max_history_chars: int = Field(6_000, gt=0)

    # Classifier: prompts, labels and truncation exactly as the adapter was trained
    classifier_config: Path = Path("../models/adapter/genre-lora/classifier_config.json")


@lru_cache
def get_settings() -> Settings:
    return Settings()
