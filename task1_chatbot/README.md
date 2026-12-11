# Task 1: Story retrieval chatbot

Ingestion and LLM inference run as Kaggle notebooks. This folder also holds the retrieval evaluation and the documents.

**Status:** the notebooks have not been run on Kaggle yet.

## Run on Kaggle

Each notebook is self-contained and needs no Python file from this repository. For both, choose a **GPU T4** accelerator and turn **Internet** on.

1. Import [ingestion_pipeline.ipynb](notebooks/ingestion_pipeline.ipynb). To score the test set, upload `eval/test_set.jsonl` as a Kaggle dataset and attach it. Use **Save Version → Save & Run All**. The output holds `snapshots/` and `<model name>.csv`.
2. Import [llm_inference.ipynb](notebooks/llm_inference.ipynb), attach the first notebook's output with **Add Input**, and run all cells. It starts vLLM, restores the snapshot and chats over the stories.

To change the embedding model, set `EMBEDDER_REPO` in both notebooks and run ingestion again.

## Layout

| Path | Content |
|---|---|
| `eval/config.py` | Model, Qdrant, chunk-size and dataset settings |
| `eval/dataset.py` | Loads the stories |
| `eval/chunking.py` | Splits stories into chunks (change the chunking strategy here) |
| `eval/embedding.py` | The embedding model |
| `eval/store.py` | Qdrant collection, writing, and search (add reranking in `Store.rank`) |
| `eval/upsert.py` | Script: dataset -> chunks -> embeddings -> Qdrant |
| `eval/retrieval_check.py` | Retrieval scores -> `eval/<model name>.csv` |
| `eval/test_set.jsonl` | Questions with their expected stories |
| `docker-compose.yml` | Local Qdrant |
| `notebooks/` | The two pipelines and data exploration |
| `docs/` | [Pipeline](docs/pipeline.md), [LLM inference](docs/llm_server.md), [chat behavior](docs/api.md) |

## Local use

```bash
docker compose up -d --wait   # Qdrant on localhost:6333
uv sync                       # data exploration notebook
uv run ruff check
uv run --group eval --env-file .env python eval/upsert.py            # rebuilds the collection
uv run --group eval --env-file .env python eval/retrieval_check.py   # the collection must already be loaded
```

The earlier FastAPI and Docker version is in git history (commit `81f6289`).
