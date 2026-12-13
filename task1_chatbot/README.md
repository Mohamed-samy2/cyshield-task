# Task 1: Story retrieval chatbot

Ingestion and LLM inference run as Kaggle notebooks. This folder also holds the retrieval evaluation and the documents.

**Status:** the chat has been run on Kaggle (T4 x2). Answer quality has not been scored yet.

## Results

| | |
|---|---|
| retrieval (hybrid + reranker, 194 questions) | hit@1 0.943, nDCG@10 0.955 |
| time to first token of an answer, one user | 1.59 s mean |
| 16 concurrent users on the LLM server | no failed requests, 1.6 answers per second |
| GPU memory | 14.11 of 30.00 GiB |

Details: [RAG pipeline](docs/rag_pipeline.md) and [chatbot](docs/chatbot.md).

## Project structure

```text
task1_chatbot/
├── notebooks/                    # run on Kaggle; self-contained
│   ├── ingestion_pipeline.ipynb  # stories -> chunks -> Qdrant snapshot, retrieval scores
│   ├── llm_inference.ipynb       # vLLM, streaming chat with tools, latency and load test, RAGAS
│   └── data_exploration.ipynb    # dataset analysis (runs locally)
├── eval/                         # local retrieval evaluation
│   ├── config.py                 # settings: model, Qdrant, chunking, reranker, dataset
│   ├── dataset.py                # loads the stories
│   ├── cleaning.py               # removes repeated paragraphs
│   ├── chunking.py               # chunking strategies (add a new one here)
│   ├── embedding.py              # the embedding model
│   ├── rerank.py                 # the rerankers
│   ├── store.py                  # Qdrant collection, writing and search, including rerank mode
│   ├── upsert.py                 # script: loads the stories into Qdrant
│   ├── retrieval_check.py        # script: scores retrieval into results/
│   ├── test_set.json             # questions with their expected stories
│   └── results/                  # scores, one CSV per model, chunking and reranker
│       └── q209/                 # runs on all 209 questions; cleaned/ = after text processing
├── docs/
│   ├── rag_pipeline.md           # the RAG pipeline and its comparisons
│   ├── pipeline.md               # ingestion and retrieval pipeline
│   ├── llm_server.md             # vLLM settings
│   ├── chatbot.md                # model, workflow, latency, load test and examples
│   ├── api.md                    # chat behavior and tools
│   └── spike_sparse.md           # why BM25 runs inside Qdrant
├── docker-compose.yml            # local Qdrant (data kept in ../data/qdrant)
├── .env.example                  # settings read by eval/config.py
├── pyproject.toml                # dependencies (groups: eval, dev)
└── uv.lock
```

`results/bge-base.csv` is from an older, smaller test set.

The two scripts in `eval/` share the same modules:

```mermaid
flowchart LR
    D[dataset.py + cleaning.py] --> U[upsert.py]
    C[chunking.py] --> U
    E[embedding.py] --> U
    U --> S[(store.py<br/>Qdrant)]
    S --> R[retrieval_check.py]
    K[rerank.py] --> R
    R --> O[results/*.csv]
```

The notebooks do not import these files; they carry their own copy of the code. A change to the pipeline in `eval/` has to be made in the notebooks too.

## Documents

| document | content |
|---|---|
| [RAG pipeline](docs/rag_pipeline.md) | preprocessing, chunking, embedding, reranker, search, evaluation and the wider retrieval comparison |
| [Chatbot](docs/chatbot.md) | model and serving, workflow architecture, context limits, examples, latency and load test |
| [Pipeline](docs/pipeline.md) | ingestion steps and stored data |
| [LLM server](docs/llm_server.md) | vLLM settings |
| [Chat behavior](docs/api.md) | how a turn works, tools |
| [BM25 spike](docs/spike_sparse.md) | why BM25 runs inside Qdrant |

## How to run

### Run on Kaggle

Each notebook is self-contained and needs no Python file from this repository. Turn **Internet** on, and choose a **GPU T4** accelerator for ingestion and **GPU T4 x2** for inference.

1. Import [ingestion_pipeline.ipynb](notebooks/ingestion_pipeline.ipynb). To score the test set, upload `eval/test_set.json` as a Kaggle dataset and attach it. Use **Save Version → Save & Run All**. The output holds `snapshots/` and `<model name>.csv`.
2. Import [llm_inference.ipynb](notebooks/llm_inference.ipynb), attach the first notebook's output and the `test_set.json` dataset with **Add Input**, and run all cells. It starts vLLM, restores the snapshot, streams chat answers, then runs the latency test (`latency.csv`), the Locust load test (`load_test.csv`) and the RAGAS evaluation.

To change the embedding model, set `EMBEDDER_REPO` in both notebooks and run ingestion again.

### Evaluate retrieval locally

You need Docker, [uv](https://docs.astral.sh/uv/) and, for reasonable speed, an NVIDIA GPU. Run every command from `task1_chatbot/`.

**Step 1: start Qdrant.**

```bash
docker compose up -d --wait   # REST API and dashboard on http://localhost:6333
```

**Step 2: create the `.env` file.**

```bash
cp -n .env.example .env   # -n keeps an existing .env
```

The defaults are the decided setup:

```ini
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=stories
EMBEDDER_REPO=BAAI/bge-large-en-v1.5
# Empty: the bge prefix is added automatically.
QUERY_PREFIX=
CHUNK_STRATEGY=merge
RERANKER_REPO=ibm-granite/granite-embedding-reranker-english-r2
RERANK_CANDIDATES=10
```

**Step 3: install the dependencies.**

```bash
uv sync --group eval
```

**Step 4: load the stories.** This deletes and rebuilds the collection.

```bash
uv run --group eval --env-file .env python eval/upsert.py
```

**Step 5: score retrieval.**

```bash
uv run --group eval --env-file .env python eval/retrieval_check.py
```

The scores are printed and written to `eval/results/`.

**Step 6 (optional): try another setup.** Edit `.env`, then repeat steps 4 and 5. Give each model and chunking its own `QDRANT_COLLECTION`.

| to change | set in `.env` |
|---|---|
| embedding model | `EMBEDDER_REPO` |
| chunking | `CHUNK_STRATEGY=merge` (by paragraph), `section` (by chapter), `group` or `recursive` |
| lines per chunk (`group`) | `LINES_PER_CHUNK=2` or `3` |
| chunk size (`recursive`) | `CHUNK_CHARS=500`, `CHUNK_OVERLAP=100` |
| reranker | `RERANKER_REPO=Qwen/Qwen3-Reranker-0.6B`, or empty for none |

`pyproject.toml` takes torch from the CUDA 12.9 index to match this machine's driver. Change or remove that entry on other hardware.
