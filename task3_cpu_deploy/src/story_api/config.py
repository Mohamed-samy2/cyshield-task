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

    # Vector DB
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "stories"
    embedder_model: str = "BAAI/bge-base-en-v1.5"
    query_prefix: str = ""

    # Chat behaviour
    max_tool_rounds: int = Field(3, ge=0)
    tool_budget_chars: int = Field(16_000, gt=0)
    max_history_chars: int = Field(6_000, gt=0)

    # Classifier
    genres_file: Path = Path("data/genres.json")
    classify_max_story_chars: int = Field(6_000, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
