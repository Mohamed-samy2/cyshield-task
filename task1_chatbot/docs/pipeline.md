# Task 1: Ingestion and Retrieval Pipeline

**Status:** ingestion runs in [ingestion_pipeline.ipynb](../notebooks/ingestion_pipeline.ipynb) on Kaggle and saves a Qdrant snapshot. [llm-inference.ipynb](../notebooks/llm-inference.ipynb) restores that snapshot, adds the reranker and runs the chat. The reasons behind each choice, with the comparisons, are in the [RAG pipeline](rag_pipeline.md); this document describes how the pieces work and how to run them.

## Overview

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        A[Hugging Face CSV<br/>1,000 stories] --> X[Remove repeated<br/>paragraphs]
        X --> B[Newline chunking<br/>+ short-line merge]
        B --> C[Prefix title and genre]
        C --> D[Dense vector<br/>bge-large]
        C --> E[BM25 vector<br/>computed by Qdrant]
        D --> F[(Qdrant<br/>stories collection)]
        E --> F
    end
    subgraph Retrieval["Retrieval (per question)"]
        Q[Question] --> QD[Dense top 25]
        Q --> QS[BM25 top 25]
        QD --> R[Reciprocal Rank Fusion]
        QS --> R
        R --> RR[Granite reranks the best 10]
        RR --> G[Top 5 chunks]
        G --> N[Top 3 get the previous<br/>and next chunk]
    end
    F -.-> QD
    F -.-> QS
```

The chat's tools (story by ID, by title, by genre, and search) are described in [chatbot.md](chatbot.md).

## Run it

On Kaggle, choose a GPU T4 accelerator, turn Internet on and use **Save Version → Save & Run All**; the notebook needs no other file from this repository. Qdrant (v1.20.2) runs inside the session. The collection is saved to `/kaggle/working/snapshots/`; attach that output to the inference notebook.

The notebook **deletes and rebuilds** the collection on every run.

## Ingestion

| Step | Behavior |
|---|---|
| Download | The dataset CSV at a pinned revision. |
| Clean | Within a story, every later copy of a paragraph is removed (compared ignoring case and spacing). It affects 20 stories and removes 121 of 20,041 paragraphs. The downloaded dataset is not changed. |
| Chunk | Splits on newlines and drops blank lines. Lines are joined until a chunk has at least 30 tokens of the embedding model; a short remainder joins the previous chunk. No overlap. About 18,100 chunks. |
| Context | The embedded text is `Title: ...`, `Genre: ...`, then the chunk. With the `section` strategy, the chapter heading is added as well. |
| Dense vector | The `EMBEDDER_REPO` model (default `BAAI/bge-large-en-v1.5`) through sentence-transformers, which applies the model's own pooling. Normalized. |
| Keyword vector | Native Qdrant BM25 (`qdrant/bm25`) with IDF. |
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
| `section` | Chapter heading, when the `section` strategy is used (empty otherwise) | no |
| `text` | Chunk text without the title/genre prefix | no |
| vector `dense` | Size set by the embedding model (1024 for bge-large), cosine | |
| vector `bm25` | Sparse term weights | |

A full story is rebuilt by joining its chunks in `chunk_idx` order with newlines. Wording is preserved; blank lines and indentation are not.

## Retrieval

1. Embed the question with the model's query prompt, if it declares one (`QUERY_PREFIX` overrides it).
2. Fetch the top 25 chunks by dense similarity and the top 25 by BM25.
3. Fuse both lists with Reciprocal Rank Fusion.
4. Rerank the best 10 with the Granite reranker and keep the top 5.
5. Give the top 3 the previous and next chunk of their story; overlapping passages are merged.

The ingestion notebook runs steps 1 to 3 (dense, BM25 and hybrid scores). The inference notebook adds steps 4 and 5. The same code is also in `eval/` (`chunking.py`, `cleaning.py`, `embedding.py`, `rerank.py`, `store.py`, `upsert.py`); keep the copies in step.

The CPU deployment ([task 3](../../task3_cpu_deploy/README.md)) reuses this pipeline with a smaller embedder (bge-small) and a lighter search: 15 candidates from each method and 8 reranked. It gives the same hit@1 (0.938).

## Evaluate retrieval

The last notebook cell runs it and writes `/kaggle/working/<model name>.csv`; the test set is scored if an attached input contains `test_set.json`. To run it locally, start Qdrant with Docker Compose; the collection must already be loaded:

```bash
docker compose up -d --wait
uv run --group eval --env-file .env python eval/upsert.py   # skip if already loaded
uv run --group eval --env-file .env python eval/retrieval_check.py
```

The local script writes `eval/results/<model name>__<chunking>.csv`; the model, chunking and reranker comparison is in [rag_pipeline.md](rag_pipeline.md#retrieval-comparison). Chunks are merged into stories (best chunk sets a story's rank) before scoring, with binary relevance: a story is relevant if it is one of the question's expected stories. Reported at k = 1, 3, 5, 10:

- **hit@k:** share of questions with an expected story in the top k.
- **recall@k:** expected stories found in the top k, divided by the number of expected stories.
- **precision@k:** expected stories in the top k, divided by k.
- **nDCG@k:** discounted gain of the expected stories, divided by the best possible for that question.
- **MRR@10:** average of 1/rank of the first expected story (0 if none is in the top 10).
- **latency_ms_mean / latency_ms_p95:** per query, including query embedding and the Qdrant search (one warm-up query per mode is not counted).
- **index_points, index_dense_dim, index_dense_mb:** collection size. Qdrant does not report bytes, so `index_dense_mb` is points x dimension x 4 bytes; BM25 vectors and payload are not included.

Results are given for `dense`, `bm25`, `hybrid` and, with a reranker, `hybrid+rerank`, per question type and for each whole set (`all`). It also checks exact title lookup.

| Question set | Source | Use |
|---|---|---|
| `test_set` (194 of 209) | `eval/test_set.json`; questions with no expected story (all genre, most unanswerable) are skipped | Main benchmark |
| `copied_sentences` (200) | Generated from story text with a fixed seed | Sanity check only; favors keyword search |

This measures retrieval only. The quality of the chat's answers is scored separately with RAGAS ([chatbot.md, section 7](chatbot.md)).

### Results

`bge-large-en-v1.5`, by-paragraph chunking after the repeated paragraphs are removed, 194 test questions:

| search | hit@1 | hit@5 | nDCG@10 | MRR@10 | mean ms |
|---|---|---|---|---|---|
| dense | 0.794 | 0.938 | 0.882 | 0.860 | 41 |
| BM25 | 0.820 | 0.907 | 0.872 | 0.859 | 3 |
| hybrid (RRF) | 0.881 | 0.954 | 0.923 | 0.913 | 35 |
| **hybrid + Granite rerank** | **0.943** | **0.969** | **0.955** | **0.954** | 152 |

Hybrid search beats either method alone, and the reranker is the largest single gain. The comparisons of models, chunkings and rerankers are in [rag_pipeline.md](rag_pipeline.md).

**Limits:** the test set was written for this dataset and has 194 scorable questions, so one question moves a score by about 0.005. The `id` questions (3) score 0 in search because they are answered by a direct lookup, not by search.

## Next steps

- Bring the reranker into the ingestion notebook's evaluation, which still scores only dense, BM25 and hybrid search.
- Score the answers on questions where retrieval succeeded and failed separately, to see how much of an error comes from search and how much from the LLM.
