# Task 1: Ingestion and Retrieval Pipeline

**Status:** ingestion and retrieval are implemented. The query router, LLM answering and the Rust API are not built yet.

## Overview

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        A[Hugging Face CSV<br/>1,000 stories] --> B[Newline chunking<br/>+ short-line merge]
        B --> C[Prefix title and genre]
        C --> D[Dense vector<br/>bge-base ONNX]
        C --> E[BM25 vector<br/>computed by Qdrant]
        D --> F[(Qdrant<br/>stories: 18,262 points)]
        E --> F
    end
    subgraph Retrieval["Retrieval (per question)"]
        Q[Question] --> QD[Dense top 100]
        Q --> QS[BM25 top 100]
        QD --> R[Reciprocal Rank Fusion]
        QS --> R
        R --> G[Group by story]
    end
    F -.-> QD
    F -.-> QS
```

## Run it

All commands run from the repository root. Requirements: `uv`, Docker with Compose, and internet access for the downloads.

```bash
uv sync                                                          # Python environment in .venv
docker compose -f task1_chatbot/docker-compose.yml up -d --wait  # Qdrant

.venv/bin/python task1_chatbot/ingest/download_dataset.py        # dataset -> data/raw/
.venv/bin/python task1_chatbot/ingest/fetch_embedder.py          # model (about 420 MB) -> models/bge-base/
.venv/bin/python task1_chatbot/ingest/ingest.py                  # about 23 minutes on 12 CPU threads
```

`ingest.py` stops if the collection already exists. Add `--recreate` to **delete it** and build it again.

## Ingestion

| Step | Behavior | Code |
|---|---|---|
| Download | Saves the unmodified CSV and records the dataset revision in `data/raw/REVISION.txt`. | `ingest/download_dataset.py` |
| Chunk | Splits on newlines and drops blank lines. Lines are joined until a chunk has at least 30 tokens; a short remainder joins the previous chunk. No overlap. | `ingest/chunk.py` |
| Context | The embedded text is `Title: ...`, `Genre: ...`, then the chunk. | `ingest/chunk.py` |
| Dense vector | `bge-base-en-v1.5` (ONNX, CPU), 768 dimensions, first-token pooling, normalized. | `ingest/embedder.py` |
| Keyword vector | Native Qdrant BM25 (`qdrant/bm25`) with IDF. See [spike_sparse.md](spike_sparse.md). | `ingest/ingest.py` |
| Store and verify | Upserts in batches of 256, then checks the point count and that all 1,000 stories are present. | `ingest/ingest.py` |

Settings such as model names, paths and the Qdrant URL are in `ingest/config.py`.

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
| vector `dense` | 768 floats, cosine | |
| vector `bm25` | Sparse term weights | |

A full story is rebuilt by joining its chunks in `chunk_idx` order with newlines. Wording is preserved; blank lines and indentation are not.

## Retrieval

1. Embed the question, adding the bge query prefix.
2. Fetch the top 100 chunks by dense similarity and the top 100 by BM25.
3. Fuse both lists with Reciprocal Rank Fusion.
4. Group by `story_id`, so each story appears once.

Retrieval currently lives in `eval/retrieval_check.py`. It will be reimplemented in the Rust API.

## Evaluate retrieval

Needs Qdrant running and ingestion completed.

```bash
.venv/bin/python task1_chatbot/eval/retrieval_check.py
```

The script reports:

- **hit@k:** share of questions whose expected story is in the top k results.
- **MRR@10:** average of 1/rank of the expected story (0 if it is not in the top 10).
- Results for `dense`, `bm25` and `hybrid` on two question sets, plus an exact title lookup check.

| Question set | Source | Use |
|---|---|---|
| Paraphrased (15) | `eval/retrieval_queries.jsonl`, written by hand | Closest to real questions |
| Copied sentences (200) | Generated from story text with a fixed seed | Sanity check only; favors keyword search |

To add a question, append one line to `eval/retrieval_queries.jsonl`:

```json
{"query": "A new keeper of a coastal beacon starts questioning why he exists", "story_id": 199924}
```

This measures retrieval only, not the quality of chatbot answers.

### Results (2026-12-01, dataset revision in `data/raw/REVISION.txt`)

| Set | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| Paraphrased | dense | 0.533 | 0.667 | 0.733 | 0.933 | 0.637 |
| Paraphrased | bm25 | 0.600 | 0.733 | 0.800 | 0.867 | 0.690 |
| Paraphrased | hybrid | 0.467 | 0.667 | 0.800 | 0.933 | 0.613 |
| Copied sentences | dense | 0.665 | 0.760 | 0.790 | 0.835 | 0.718 |
| Copied sentences | bm25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Copied sentences | hybrid | 0.890 | 0.980 | 1.000 | 1.000 | 0.934 |

Exact title lookup (case-insensitive) found 1,000 of 1,000 stories.

**Limits:** 15 paraphrased questions are too few to rank the three modes (one question changes a score by about 0.07). Some are generic enough that several stories could answer them, while only one counts as correct.

## Tests

```bash
.venv/bin/pytest -q task1_chatbot     # chunking and title normalization
.venv/bin/ruff check task1_chatbot
```

## Next steps

- Decide on a reranker (`bge-reranker-base`) and measure its effect on hit@5 and latency.
- Grow the paraphrased set to about 50 questions.
- Build the query router, context assembly, LLM answering (Qwen2.5-3B on vLLM) and `/chat` in Rust.
