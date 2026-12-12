# Task 1: Ingestion and Retrieval Pipeline

**Status:** ingestion runs in [ingestion_pipeline.ipynb](../notebooks/ingestion_pipeline.ipynb), not yet run on Kaggle.

## Overview

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        A[Hugging Face CSV<br/>1,000 stories] --> B[Newline chunking<br/>+ short-line merge]
        B --> C[Prefix title and genre]
        C --> D[Dense vector<br/>sentence-transformers]
        C --> E[BM25 vector<br/>computed by Qdrant]
        D --> F[(Qdrant<br/>stories collection)]
        E --> F
    end
    subgraph Retrieval["Retrieval (per question)"]
        Q[Question] --> QD[Dense top 100]
        Q --> QS[BM25 top 100]
        QD --> R[Reciprocal Rank Fusion]
        QS --> R
        R --> G[Top K chunks]
    end
    F -.-> QD
    F -.-> QS
```

## Run it

On Kaggle, choose a GPU T4 accelerator, turn Internet on and use **Save Version → Save & Run All**; the notebook needs no other file from this repository. Qdrant (v1.20.2) runs inside the session. The collection is saved to `/kaggle/working/snapshots/`; attach that output to the inference notebook.

The notebook **deletes and rebuilds** the collection on every run.

## Ingestion

| Step | Behavior |
|---|---|
| Download | The dataset CSV at a pinned revision. |
| Chunk | Splits on newlines and drops blank lines. Lines are joined until a chunk has at least 30 tokens of the embedding model; a short remainder joins the previous chunk. No overlap. |
| Context | The embedded text is `Title: ...`, `Genre: ...`, then the chunk. |
| Dense vector | The `EMBEDDER_REPO` model through sentence-transformers, which applies the model's own pooling. Normalized. |
| Keyword vector | Native Qdrant BM25 (`qdrant/bm25`) with IDF. See [spike_sparse.md](spike_sparse.md). |
| Store and verify | Upserts in batches of 256, then checks the point count and that all 1,000 stories are present. |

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

1. Embed the question with the model's query prompt, if it declares one (`QUERY_PREFIX` overrides it).
2. Fetch the top 100 chunks by dense similarity and the top 100 by BM25.
3. Fuse both lists with Reciprocal Rank Fusion.
4. Rerank the best 10 with the Granite reranker and keep the top 5.
5. Give the top 3 the previous and next chunk of their story; overlapping passages are merged.

Why these choices: [README](../README.md#decisions).

The retrieval code is in both notebooks and, split by role (`chunking.py`, `embedding.py`, `store.py`, `upsert.py`), in `eval/`; keep the copies in step. See [api.md](api.md) for the chat behavior.

## Evaluate retrieval

The last notebook cell runs it and writes `/kaggle/working/<model name>.csv`; the test set is scored if an attached input contains `test_set.json`. To run it locally, start Qdrant with Docker Compose; the collection must already be loaded:

```bash
docker compose up -d --wait
uv run --group eval --env-file .env python eval/upsert.py   # skip if already loaded
uv run --group eval --env-file .env python eval/retrieval_check.py
```

The local script writes `eval/results/<model name>__<chunking>.csv`; the model, chunking and reranker comparison is in the [README](../README.md#retrieval-comparison). Chunks are merged into stories (best chunk sets a story's rank) before scoring, with binary relevance: a story is relevant if it is one of the question's expected stories. Reported at k = 1, 3, 5, 10:

- **hit@k:** share of questions with an expected story in the top k.
- **recall@k:** expected stories found in the top k, divided by the number of expected stories.
- **precision@k:** expected stories in the top k, divided by k.
- **nDCG@k:** discounted gain of the expected stories, divided by the best possible for that question.
- **MRR@10:** average of 1/rank of the first expected story (0 if none is in the top 10).
- **latency_ms_mean / latency_ms_p95:** per query, including query embedding and the Qdrant search (one warm-up query per mode is not counted).
- **index_points, index_dense_dim, index_dense_mb:** collection size. Qdrant does not report bytes, so `index_dense_mb` is points x dimension x 4 bytes; BM25 vectors and payload are not included.

Results are given for `dense`, `bm25` and `hybrid`, per question type and for each whole set (`all`). It also checks exact title lookup.

| Question set | Source | Use |
|---|---|---|
| `test_set` (194 of 209) | `eval/test_set.json`; questions with no expected story (all genre, most unanswerable) are skipped | Main benchmark |
| `copied_sentences` (200) | Generated from story text with a fixed seed | Sanity check only; favors keyword search |

This measures retrieval only, not the quality of chatbot answers.

### Earlier results, with chunks grouped by story (2026-12-01, `bge-base-en-v1.5`, previous 15 paraphrased questions; dataset revision in `../data/raw/REVISION.txt`)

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

## Next steps

- Bring the chosen chunking and reranker into the notebooks, which still use their own `merge` code without reranking.
- Run both notebooks on Kaggle and evaluate the chat answers (see [llm_server.md](llm_server.md)).
