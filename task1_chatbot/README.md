# Task 1: Story retrieval chatbot

A self-contained Python project: ingestion into Qdrant, hybrid search, and a chat API (FastAPI + LangChain tools). It shares only `../data`, `../models` and the assessment PDF.

**Status:** tested with a fake model. Not yet tested with a real LLM.

All commands run from this folder.

```bash
uv sync                                          # creates task1_chatbot/.venv
docker compose up -d qdrant

uv run python -m chatbot.ingest.download_dataset # -> ../data/raw
uv run python -m chatbot.ingest.fetch_embedder   # EMBEDDER_REPO -> ../models/<model name>
uv run python -m chatbot.ingest.ingest           # about 23 minutes on CPU; --recreate rebuilds
uv run python -m chatbot.ingest.fetch_gguf       # GGUF_REPO -> ../models/<model name>

docker compose up -d --build
```

Chat page: <http://localhost:8080>. To run the API on the host instead:

```bash
docker compose up -d qdrant llm
uv run uvicorn chatbot.api.app:create_app --factory --port 8080
```

## Layout

| Path | Content |
|---|---|
| `src/chatbot/` | Settings, embeddings, search (`search.py`) |
| `src/chatbot/ingest/` | Download, chunking, loading |
| `src/chatbot/api/` | Tools, chat loop, sessions, web page |
| `tests/` | `uv run pytest` and `uv run ruff check` |
| `eval/` | `uv run python eval/retrieval_check.py` -> `eval/<model name>.csv` |
| `notebooks/` | Data exploration (choose this folder's `.venv` as the kernel) |
| `docs/` | [Pipeline](docs/pipeline.md), [API](docs/api.md), [LLM server](docs/llm_server.md) |
