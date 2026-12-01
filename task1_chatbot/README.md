# Task 1: Story retrieval chatbot

Ingestion and LLM inference run as Google Colab notebooks. This folder also holds the retrieval evaluation and the documents.

**Status:** the notebooks have not been run on Colab yet.

## Run on Colab

1. Copy the `eval/` folder to `MyDrive/story-ai/eval/` on Google Drive.
2. Open [ingestion_pipeline.ipynb](notebooks/ingestion_pipeline.ipynb) with a GPU runtime and run all cells. It builds the collection, saves a snapshot to `MyDrive/story-ai/snapshots/` and writes `MyDrive/story-ai/eval/<model name>.csv`.
3. Open [llm_inference.ipynb](notebooks/llm_inference.ipynb) with a GPU runtime and run all cells. It starts vLLM, restores the snapshot and chats over the stories.

To change the embedding model, set `EMBEDDER_REPO` in both notebooks and run ingestion again.

## Layout

| Path | Content |
|---|---|
| `eval/search.py` | Embedder and hybrid search, shared by the evaluation and both notebooks |
| `eval/retrieval_check.py` | Retrieval scores -> `eval/<model name>.csv` |
| `eval/qdrant_server.py` | Qdrant inside Colab, snapshots to Drive |
| `eval/test_set.jsonl` | Questions with their expected stories |
| `docker-compose.yml` | Local Qdrant |
| `notebooks/` | The two pipelines and data exploration |
| `docs/` | [Pipeline](docs/pipeline.md), [LLM inference](docs/llm_server.md), [chat behavior](docs/api.md) |

## Local use

```bash
docker compose up -d --wait   # Qdrant on localhost:6333
uv sync                       # data exploration notebook
uv run ruff check
uv run --group eval --env-file .env python eval/retrieval_check.py   # the collection must already be loaded
```

The earlier FastAPI and Docker version is in git history (commit `81f6289`).
