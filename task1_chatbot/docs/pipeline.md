# Task 1: Ingestion and Retrieval Pipeline

**Status:** ingestion, retrieval and the Python chat API are implemented. Answers from the real LLM have not been tested yet.

## Overview

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        A[Hugging Face CSV<br/>1,000 stories] --> B[Newline chunking<br/>+ short-line merge]
        B --> C[Prefix title and genre]
        C --> D[Dense vector<br/>ONNX embedder]
        C --> E[BM25 vector<br/>computed by Qdrant]
        D --> F[(Qdrant<br/>stories: 18,262 points)]
        E --> F
    end
    subgraph Retrieval["Retrieval (per question)"]
        Q[Question] --> QD[Dense top 100]
        Q --> QS[BM25 top 100]
        QD --> R[Reciprocal Rank Fusion]
        QS --> R
        R --> G[Group by story in code]
    end
    F -.-> QD
    F -.-> QS
```

## Run it

All commands run from `task1_chatbot/`. Requirements: `uv`, Docker with Compose, and internet access for the downloads.

```bash
uv sync                                                          # Python environment in task1_chatbot/.venv
docker compose up -d --wait  # Qdrant

uv run python -m chatbot.ingest.download_dataset        # dataset -> data/raw/
uv run python -m chatbot.ingest.fetch_embedder          # EMBEDDER_REPO -> models/<model name>/
uv run python -m chatbot.ingest.ingest                  # about 23 minutes on 12 CPU threads
```

`ingest.py` stops if the collection already exists. Add `--recreate` to **delete it** and build it again.

## Ingestion

| Step | Behavior | Code |
|---|---|---|
| Download | Saves the unmodified CSV and records the dataset revision in `../data/raw/REVISION.txt`. | `src/chatbot/ingest/download_dataset.py` |
| Chunk | Splits on newlines and drops blank lines. Lines are joined until a chunk has at least 30 tokens; a short remainder joins the previous chunk. No overlap. | `src/chatbot/ingest/chunk.py` |
| Context | The embedded text is `Title: ...`, `Genre: ...`, then the chunk. | `src/chatbot/ingest/chunk.py` |
| Dense vector | The `EMBEDDER_REPO` model (ONNX, CPU), first-token pooling, normalized. Changing the model needs `ingest --recreate`. | `src/chatbot/embedder.py` |
| Keyword vector | Native Qdrant BM25 (`qdrant/bm25`) with IDF. See [spike_sparse.md](spike_sparse.md). | `src/chatbot/ingest/ingest.py` |
| Store and verify | Upserts in batches of 256, then checks the point count and that all 1,000 stories are present. | `src/chatbot/ingest/ingest.py` |

Settings such as model names, paths and the Qdrant URL are in `src/chatbot/config.py`.

## Stored data

Collection `stories`: one point per chunk. The point ID is derived from the story ID and chunk number.

| Field | Content | Indexed |
|---|---|---|
| `story_id` | Dataset ID | yes |
| `title` | Original title | no |
| `title_norm` | Lowercase title with collapsed spaces, for exact lookup | yes |
| `genre` | Genre label | yes |
| `chunk_idx` | Position in the story, from 0 | yes |
| `text` | Chunk text without the title/genre prefix | no |
| vector `dense` | Size set by the embedding model, cosine | |
| vector `bm25` | Sparse term weights | |

A full story is rebuilt by joining its chunks in `chunk_idx` order with newlines. Wording is preserved; blank lines and indentation are not.

## Retrieval

1. Embed the question, adding the bge query prefix (`QUERY_PREFIX` in `config.py`).
2. Fetch the top 100 chunks by dense similarity and the top 100 by BM25.
3. Fuse both lists with Reciprocal Rank Fusion.
4. Take the top 200 fused chunks and group them by `story_id` in code, so each story appears once. Qdrant's grouped query is not used: its hybrid rankings varied between identical runs.

The API and the evaluation share this code (`src/chatbot/search.py`). See [api.md](api.md) for the chat API.

## Evaluate retrieval

Needs Qdrant running and ingestion completed.

```bash
uv run python eval/retrieval_check.py
```

The script prints the scores and writes them to `eval/<model name>.csv`:

- **hit@k:** share of questions with an expected story in the top k results.
- **MRR@10:** average of 1/rank of the first expected story (0 if none is in the top 10).
- Results for `dense`, `bm25` and `hybrid`, per question type and for each whole set (`all`). It also checks exact title lookup.

| Question set | Source | Use |
|---|---|---|
| `test_set` (52 of 60) | `eval/test_set.jsonl`; questions with no expected story (all genre, most unanswerable) are skipped | Main benchmark |
| `copied_sentences` (200) | Generated from story text with a fixed seed | Sanity check only; favors keyword search |

This measures retrieval only, not the quality of chatbot answers.

### Earlier results (2026-12-01, `bge-base-en-v1.5`, previous 15 paraphrased questions; dataset revision in `../data/raw/REVISION.txt`)

| Set | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| Paraphrased | dense | 0.533 | 0.667 | 0.733 | 0.933 | 0.637 |
| Paraphrased | bm25 | 0.600 | 0.733 | 0.800 | 0.867 | 0.690 |
| Paraphrased | hybrid | 0.467 | 0.800 | 0.933 | 0.933 | 0.641 |
| Copied sentences | dense | 0.665 | 0.760 | 0.790 | 0.835 | 0.718 |
| Copied sentences | bm25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Copied sentences | hybrid | 0.910 | 1.000 | 1.000 | 1.000 | 0.955 |

Exact title lookup (case-insensitive) found 1,000 of 1,000 stories.

**Limits:** 15 paraphrased questions are too few to rank the three modes (one question changes a score by about 0.07). Some are generic enough that several stories could answer them, while only one counts as correct.

## Tests

```bash
uv run pytest     # chunking and title normalization
uv run ruff check
```

## Next steps

- Decide on a reranker (`bge-reranker-base`) and measure its effect on hit@5 and latency.
- Run the API against the real model (see [llm_server.md](llm_server.md)) and evaluate the answers.
