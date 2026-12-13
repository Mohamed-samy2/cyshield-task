# Task 1: Story retrieval chatbot

Ingestion and LLM inference run as Kaggle notebooks. This folder also holds the retrieval evaluation and the documents.

**Status:** the notebooks have not been run on Kaggle yet.

## Project structure

```text
task1_chatbot/
├── notebooks/                    # run on Kaggle; self-contained
│   ├── ingestion_pipeline.ipynb  # stories -> chunks -> Qdrant snapshot, retrieval scores
│   ├── llm_inference.ipynb       # vLLM server, snapshot restore, tool-calling chat, RAGAS scores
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
│   ├── pipeline.md               # ingestion and retrieval pipeline
│   ├── llm_server.md             # vLLM settings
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

Documents: [pipeline](docs/pipeline.md), [LLM inference](docs/llm_server.md), [chat behavior](docs/api.md), [BM25 spike](docs/spike_sparse.md).

## RAG pipeline

```mermaid
flowchart TD
    subgraph Ingestion
        A[1,000 stories] --> B[1. Remove repeated paragraphs]
        B --> C[2. Chunk on newlines<br/>add title, genre]
        C --> D[3. bge-large dense vector]
        C --> E[3. BM25 vector]
        D --> F[(Qdrant)]
        E --> F
    end
    subgraph Search
        Q[Question] --> G[Dense top 25]
        Q --> H[BM25 top 25]
        G --> I[RRF fusion]
        H --> I
        I --> J[4. Granite reranks the top 10]
        J --> K[Keep the top 5]
        K --> L[5. Add previous and next chunk to the top 3]
        L --> M[LLM]
    end
    F --> G
    F --> H
```

Unless a table says otherwise, its numbers are story-level scores on the 194 scorable questions of the test set (see [6. Evaluation](#6-evaluation-pipeline)).

### 1. Text preprocessing

Some stories repeat whole paragraphs. When the data is loaded, every later copy of a paragraph within the same story is removed. Paragraphs are compared ignoring case and spacing. Near-identical paragraphs are kept, and the downloaded dataset is not changed.

This affects 20 of the 1,000 stories and removes 121 of 20,041 paragraphs.

Examples (paragraphs are counted from 1, without blank lines; the text is shortened):

| Story | What repeats |
|---|---|
| `254530` "Threads Beyond Time" | 23 of 66 paragraphs. "And as the sun set over the city, casting its golden light upon the streets below, Amir and Leila continued their journey…" appears again and again at the end |
| `776721` "The Chronicles of the Paranormal Detective" | 18 of 62. "As the magical barrier that had trapped the village began to weaken…" appears four times, every second paragraph |
| `204942` "The Sands of Time" | 17 of 33. The story starts over: "In the heart of ancient Egypt, during the era of the New Kingdom, there lived a young, ambitious scribe named Nebiru…" comes back with the paragraphs after it (54% of the characters are copies) |

Before and after, in miniature:

```text
before                              after
P1  Nebiru, a young scribe…         P1  Nebiru, a young scribe…
P2  His life was routine…           P2  His life was routine…
…                                   …
P16 Nebiru, a young scribe…         (removed: copy of P1)
P17 His life was routine…           (removed: copy of P2)
```

The copies add nothing, and they can take several of the 5 places given to the LLM. Code: [cleaning.py](eval/cleaning.py).

### 2. Chunking

- The story is split on `\n`, so a chunk follows the author's paragraphs.
- Lines under 30 tokens (verse, short dialogue, "The End") are joined with the next ones until the chunk has at least 30 tokens. There is no overlap.
- Before embedding, each chunk gets its **title** and **genre**. The same text is used for the dense vector, BM25 and the reranker.

A real chunk, as it is embedded (story `636748`):

```text
Title: Serpent's Sinister Shadow
Genre: Spy Fiction
"I heard you were looking for me," he said in a gravelly voice.
"Yes, I am," Amelia replied, her eyes never leaving his face. "What do you know about Viktor Volkov?"
```

The header lets a passage be found by its story's title or genre even when the paragraph itself names neither. Code: [chunking.py](eval/chunking.py).

**Chunking strategies tried**, bge-large, hybrid, no rerank, before text processing, first 121 questions (113 scorable):

| chunking | chunks | hit@1 | hit@5 | nDCG@10 |
|---|---|---|---|---|
| by paragraph | 18,262 | 0.850 | 0.938 | 0.908 |
| every 3 lines (`group3`) | 7,032 | 0.841 | 0.947 | 0.905 |
| every 2 lines (`group2`) | 10,273 | 0.832 | 0.947 | 0.898 |
| 500 characters, 100 overlap (`recursive`) | 17,193 | 0.823 | 0.956 | 0.900 |

**With and without chapter headings**, after text processing, with the final reranker:

| chunking | hit@1 | hit@5 | nDCG@10 | MRR@10 | chunks |
|---|---|---|---|---|---|
| `section` (with chapter) | 0.943 | 0.969 | 0.955 | 0.954 | 18,136 |
| by paragraph (without chapter) | 0.943 | 0.969 | 0.955 | 0.954 | 18,142 |

The two are tied, because only 185 stories have such headings. The default is chunking by paragraph (`merge`), which is simpler. `section` is still available with `CHUNK_STRATEGY=section`.

### 3. Embedding and BM25

**Dense model: [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5)** (1024 dimensions, run on the GPU). The stories are in English, so an English model is enough. Questions are embedded with the prefix `Represent this sentence for searching relevant passages: `.

**Keyword search: Qdrant BM25** (`qdrant/bm25`, with IDF), computed inside the Qdrant server. It catches names and exact words that the dense model can miss. Both vectors are stored on the same point, so hybrid search is one query.

**Model comparison** (by-paragraph chunking, before text processing, Qwen3 reranker on the top 10):

| model | dim | dense MB | dense hit@1 | dense ms | hybrid hit@1 | hybrid nDCG@10 | hybrid ms | + rerank nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) | 384 | 28 | 0.742 | 26 | 0.835 | 0.901 | 24 | 0.946 |
| [bge-base](https://huggingface.co/BAAI/bge-base-en-v1.5) | 768 | 56 | 0.768 | 24 | 0.840 | 0.906 | 26 | 0.947 |
| **[bge-large](https://huggingface.co/BAAI/bge-large-en-v1.5)** | 1024 | 75 | 0.794 | 41 | **0.887** | 0.924 | 32 | 0.948 |
| [Yuan 2.0](https://huggingface.co/IEITYuan/Yuan-embedding-2.0-en) | 1024 | 75 | 0.794 | 100 | 0.861 | 0.915 | 92 | 0.942 |
| [Jasper 600M](https://huggingface.co/infgrad/Jasper-Token-Compression-600M) | 2048 | 150 | 0.835 | 103 | 0.881 | 0.931 | 102 | 0.957 |

bge-large was chosen for the best hybrid hit@1 at low latency. Jasper is stronger in dense search and slightly ahead after reranking, but needs twice the index and about three times the time. With a reranker all five are within about three questions of each other. bge-small is the lighter choice on CPU.

**Dense, BM25 and hybrid** with the final chunking:

| search | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense only | 0.794 | 0.918 | 0.938 | 0.964 | 0.882 | 0.860 | 41 | 66 |
| BM25 only | 0.820 | 0.881 | 0.907 | 0.938 | 0.872 | 0.859 | 3 | 4 |
| **hybrid (RRF)** | 0.881 | 0.943 | 0.954 | 0.969 | 0.923 | 0.913 | 35 | 67 |

Hybrid beats either method alone.

### 4. Reranker

**Model: [ibm-granite/granite-embedding-reranker-english-r2](https://huggingface.co/ibm-granite/granite-embedding-reranker-english-r2)**, a cross-encoder that reads the question and one chunk together and scores the pair. It reorders the best 10 chunks of the hybrid search. It gave the best accuracy of the rerankers tested.

**Reranker comparison** (bge-large, by-paragraph chunking, before text processing, top 10 reranked; latency is the whole query):

| reranker | hit@1 | hit@5 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|
| none (hybrid only) | 0.887 | 0.954 | 0.924 | 0.915 | 32 | 51 |
| **Granite r2** | **0.943** | 0.969 | **0.955** | **0.954** | 161 | 199 |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 0.928 | 0.969 | 0.948 | 0.945 | 311 | 358 |
| [ms-marco-MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2) | 0.902 | 0.969 | 0.937 | 0.930 | 64 | 88 |
| [bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | 0.887 | 0.969 | 0.931 | 0.923 | 127 | 169 |

Granite has the best hit@1 and nDCG@10 and is about twice as fast as Qwen3. Its lead over Qwen3 is about three questions. The hybrid baseline itself moves by up to three questions between runs (0.871 to 0.887 hit@1).

With the final setup, reranking raises hit@1 from 0.881 to 0.943 and the mean latency from 35 to 152 ms.


### 5. Search

1. Take the top 25 chunks by meaning (dense) and the top 25 by BM25.
2. Fuse the two lists with Reciprocal Rank Fusion (RRF): a chunk scores by its rank in each list, so the two different score scales do not matter.
3. Rerank the best 10 fused chunks with Granite.
4. Keep the top 5.
5. For the top 3, add the previous and the next chunk of the same story, so the LLM does not get a paragraph cut off from its context. Overlapping passages are merged.

A question that names a story id is answered by a direct lookup, not by search (see [chat behavior](docs/api.md)). Code: [store.py](eval/store.py).

**Techniques compared**:

| technique | hit@1 | hit@5 | nDCG@10 | MRR@10 | mean ms |
|---|---|---|---|---|---|
| dense | 0.794 | 0.938 | 0.882 | 0.860 | 41 |
| BM25 | 0.820 | 0.907 | 0.872 | 0.859 | 3 |
| hybrid (RRF) | 0.881 | 0.954 | 0.923 | 0.913 | 35 |
| **hybrid + rerank** | **0.943** | **0.969** | **0.955** | **0.954** | 152 |

**Neighbour chunks** change what the LLM reads, not which stories are found, so they are measured by whether the answer text is in the top 5 passages (175 questions):

| passages | answer present | context size |
|---|---|---|
| top 5 chunks | 0.909 | about 1,650 characters |
| top 5, top 3 with neighbours | 0.920 | about 2,765 characters |

**Candidates per method:** the tables above were measured with 100 from each. In a check with `section` chunking, lowering it to 25 kept the same hit@1, hit@5 and hit@10 with the reranker (nDCG@10 .954 instead of .955).

**By question type**, hit@1 / nDCG@10:

| type | questions | hybrid | hybrid + Granite |
|---|---|---|---|
| plot | 57 | 0.877 / 0.935 | 0.930 / 0.960 |
| detail | 37 | 0.919 / 0.960 | 1.000 / 1.000 |
| middle | 27 | 1.000 / 1.000 | 1.000 / 1.000 |
| end | 26 | 1.000 / 1.000 | 1.000 / 1.000 |
| theme | 12 | 0.750 / 0.874 | 0.917 / 0.969 |
| typo | 10 | 0.400 / 0.613 | 0.800 / 0.800 |
| multi | 10 | 1.000 / 0.929 | 1.000 / 0.936 |
| unanswerable | 9 | 0.889 / 0.928 | 0.889 / 0.944 |
| title | 3 | 1.000 / 1.000 | 1.000 / 1.000 |
| id | 3 | 0.000 / 0.000 | 0.000 / 0.000 |

The reranker helps most on `typo` and `theme` questions.

### 6. Evaluation pipeline

```mermaid
flowchart LR
    A[Dataset] --> B[upsert.py<br/>clean, chunk, embed] --> C[(Qdrant)]
    T[test_set.json] --> D[retrieval_check.py]
    S[200 copied sentences] --> D
    C --> D
    D --> E[dense / BM25 / hybrid /<br/>hybrid+rerank] --> F[results/*.csv]
```

**Questions.** [test_set.json](eval/test_set.json) has 209 questions. Each has a type, the expected story ids (`gold_story_ids`), a reference answer (`gold_answer`) and evidence text. 194 name at least one story and are scored for retrieval; the rest (the `genre` and most `unanswerable` questions) cannot be. A second set of 200 sentences copied from stories is a sanity check that favours keyword search.

**Steps.**

1. `upsert.py` rebuilds the collection with one model and one chunking strategy.
2. `retrieval_check.py` runs every question in each search mode.
3. Each search returns 50 chunks, which are merged into stories in rank order.
4. The top stories are compared with the expected ones.
5. Scores are written per question type to `eval/results/<model>__<chunking>__<reranker>-top10.csv`.

**Metrics.**

| metric | meaning |
|---|---|
| hit@k | an expected story is in the top k |
| recall@k | share of the expected stories in the top k |
| precision@k | share of the top k that is expected |
| nDCG@k | like recall, but a higher position counts more |
| MRR@10 | 1 / position of the first expected story |
| mean and p95 latency | per query: embedding, search and reranking; one warm-up query is not counted |


**Answer quality.** Section 7 of [llm_inference.ipynb](notebooks/llm_inference.ipynb) runs the test questions through the chat and scores the answers with RAGAS (faithfulness, context precision, context recall, factual correctness). It has not been run yet.

To run the evaluation yourself, see [How to run](#how-to-run).

### GPU use

RTX 2060 (6,144 MiB), bge-large in fp16 with Granite, measured with `nvidia-smi` once a second:

| stage | peak memory | GPU utilisation while busy (mean / max) |
|---|---|---|
| idle | 279 MiB | 0% |
| embedding all chunks | 1,755 MiB | 74% / 94% |
| search and rerank (evaluation) | 2,347 MiB | 53% / 82% |

In PyTorch the bge-large weights take 648 MiB and the Granite weights 577 MiB. The chat LLM is not included.

## Retrieval comparison

Three embedding models, four chunking strategies and one reranker, scored on the same 1,000 stories. Every number below comes from the CSV files in `eval/results/`.

### Setup

| | |
|---|---|
| Embedding models | `BAAI/bge-large-en-v1.5` (query prefix `Represent this sentence for searching relevant passages: `), `IEITYuan/Yuan-embedding-2.0-en`, `Qwen/Qwen3-Embedding-0.6B`; all 1024 dimensions |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` on the top 10, 20 or 50 hybrid chunks |
| Search modes | `dense` (cosine), `bm25`, `hybrid` (both, fused with RRF), `hybrid+rerank` |
| Hardware | RTX 2060 (6 GB), local Qdrant |
| `test_set` | 209 questions in `eval/test_set.json`, 194 of them scorable. The wider comparison further down used only the first 121 (113 scorable) |
| `copied_sentences` | 200 sentences copied from stories: a sanity check that favours keyword search |

Chunks are merged into stories before scoring. A story is relevant if it is one of the question's expected stories. Latency is per query and includes query embedding, search and reranking.

### Full test set: 194 scorable questions (bge-large and Yuan, Qwen3 reranker)

`eval/test_set.json` has 209 questions, of which 194 name at least one story to find. Only the recommended setup was re-run on it: by-paragraph chunking, with the reranker on the top 10 hybrid chunks, for bge-large and, for comparison, Yuan 2.0. CSVs: `eval/results/q209/`.

| model | mode | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-large | dense | 0.794 | 0.918 | 0.938 | 0.964 | 0.960 | 0.882 | 0.860 | 41 | 71 |
| bge-large | bm25 | 0.820 | 0.881 | 0.907 | 0.938 | 0.933 | 0.872 | 0.859 | 4 | 5 |
| bge-large | hybrid | 0.887 | 0.933 | 0.954 | 0.969 | 0.966 | 0.924 | 0.915 | 32 | 51 |
| bge-large | hybrid+rerank | 0.928 | 0.964 | 0.969 | 0.969 | 0.966 | 0.948 | 0.945 | 311 | 358 |
| Yuan 2.0 | dense | 0.794 | 0.871 | 0.902 | 0.938 | 0.926 | 0.855 | 0.841 | 100 | 172 |
| Yuan 2.0 | bm25 | 0.820 | 0.881 | 0.907 | 0.933 | 0.928 | 0.870 | 0.858 | 4 | 5 |
| Yuan 2.0 | hybrid | 0.861 | 0.943 | 0.954 | 0.969 | 0.965 | 0.915 | 0.903 | 92 | 164 |
| Yuan 2.0 | hybrid+rerank | 0.923 | 0.954 | 0.954 | 0.969 | 0.965 | 0.942 | 0.939 | 400 | 534 |

By question type, hit@1 / nDCG@10:

| type | questions | bge hybrid | bge + rerank | Yuan hybrid | Yuan + rerank |
|---|---|---|---|---|---|
| plot | 57 | 0.877 / 0.935 | 0.947 / 0.970 | 0.754 / 0.882 | 0.930 / 0.963 |
| detail | 37 | 0.919 / 0.960 | 0.946 / 0.980 | 0.892 / 0.954 | 0.946 / 0.973 |
| middle | 27 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| end | 26 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| theme | 12 | 0.750 / 0.874 | 0.833 / 0.911 | 0.750 / 0.872 | 0.833 / 0.903 |
| typo | 10 | 0.500 / 0.636 | 0.800 / 0.800 | 0.800 / 0.830 | 0.800 / 0.830 |
| multi | 10 | 1.000 / 0.929 | 1.000 / 0.936 | 1.000 / 0.909 | 1.000 / 0.913 |
| unanswerable | 9 | 0.889 / 0.928 | 0.778 / 0.903 | 0.889 / 0.889 | 0.778 / 0.848 |
| title | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| id | 3 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |

- **bge-large and Yuan are tied with the reranker** (nDCG@10 within 0.006, about one question). bge-large is the faster of the two, so the recommendation stands.
- **Reranking still helps:** hit@1 rises by about 0.04 to 0.06 over hybrid for both models.
- **`middle` and `end` score 1.000 everywhere.** Scoring is per story, and these questions name characters or places that identify the story, so where the answer sits makes no difference to finding it. They would matter for scoring the chatbot's answers or passage-level retrieval.
- **`typo` is the weak type for bge-large in hybrid** (hit@1 0.500); the reranker lifts it to 0.800, the same as Yuan.
- **`multi`:** every setup puts a correct story first; recall@10 is below 1 because some of the other correct stories are missed.
- **`unanswerable`** here means the story exists but the fact does not. These scores only show the story was found, not that the chatbot declines. The reranker lowers hit@1 on them by one question.
- **`id`** still scores 0: it needs a direct lookup.

The sections below are the wider comparison (more models, chunkings and rerank depths), measured on the first 121 questions. Their numbers are not comparable with the table above.

### Chunking strategies

| label | strategy | chunks | dense vectors (MB) |
|---|---|---|---|
| by paragraph (`merge` in code and file names) | Lines joined until a chunk has at least 30 tokens; no overlap | 18,262 | 75 |
| `group3` | Every 3 non-empty lines | 7,032 | 29 |
| `group2` | Every 2 non-empty lines | 10,273 | 42 |
| `recursive500-100` | `RecursiveCharacterTextSplitter`, 500 characters, 100 overlap | 17,193 | 70 |

Chunk counts are for bge-large; the other tokenizers give 18,251 when chunking by paragraph. The size column is points x 1024 x 4 bytes and leaves out BM25 vectors and payload.

### Summary

- **Hybrid beats dense and BM25 alone** on the test set.
- **In hybrid mode the models and chunkings are close:** hit@5 is 0.93 to 0.96 and nDCG@10 0.87 to 0.91. One question is about 0.01.
- **bge-large with by-paragraph chunking is the best default:** the highest hybrid nDCG@10 and hit@1 (tied within 0.002 with Yuan `group3` on nDCG@10), at about a third of the latency of the other two models.
- **Dense search prefers the smaller chunks** (by paragraph, `recursive500-100`); **BM25 prefers `group3`.**
- **Reranking is the largest single gain.** Top 10 gets nearly all of it for about 0.3 s per query.

The choice made since then is in [RAG pipeline](#rag-pipeline).

### Test set: hybrid

The best score in each column is in bold.

| model | chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bge-large | by paragraph | **0.850** | 0.920 | 0.938 | **0.965** | **0.908** | **0.890** | 33 | 52 |
| bge-large | group3 | 0.841 | 0.920 | 0.947 | **0.965** | 0.905 | 0.886 | 36 | 54 |
| bge-large | group2 | 0.832 | 0.920 | 0.947 | 0.956 | 0.898 | 0.879 | 37 | 54 |
| bge-large | recursive500-100 | 0.823 | 0.929 | **0.956** | **0.965** | 0.900 | 0.879 | 32 | 43 |
| Yuan 2.0 | by paragraph | 0.761 | 0.920 | 0.938 | 0.956 | 0.870 | 0.841 | 91 | 177 |
| Yuan 2.0 | group3 | 0.841 | **0.938** | **0.956** | 0.956 | 0.907 | **0.890** | 105 | 192 |
| Yuan 2.0 | group2 | 0.779 | **0.938** | 0.947 | **0.965** | 0.885 | 0.858 | 101 | 180 |
| Yuan 2.0 | recursive500-100 | 0.796 | 0.903 | **0.956** | 0.956 | 0.882 | 0.857 | 122 | 269 |
| Qwen3 0.6B | by paragraph | 0.823 | 0.920 | **0.956** | **0.965** | 0.900 | 0.879 | 85 | 136 |
| Qwen3 0.6B | group3 | 0.814 | **0.938** | **0.956** | 0.956 | 0.896 | 0.876 | 97 | 201 |
| Qwen3 0.6B | group2 | 0.752 | 0.929 | 0.947 | **0.965** | 0.875 | 0.845 | 97 | 185 |
| Qwen3 0.6B | recursive500-100 | 0.814 | 0.903 | 0.929 | 0.947 | 0.887 | 0.867 | 110 | 206 |

### Test set: dense

The best score in each column is in bold.

| model | chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bge-large | by paragraph | **0.752** | 0.885 | **0.912** | **0.956** | **0.857** | **0.826** | 42 | 65 |
| bge-large | group3 | 0.699 | 0.832 | 0.876 | 0.920 | 0.812 | 0.777 | 36 | 54 |
| bge-large | group2 | 0.708 | 0.841 | 0.858 | 0.920 | 0.816 | 0.783 | 39 | 62 |
| bge-large | recursive500-100 | 0.743 | **0.894** | **0.912** | 0.947 | 0.850 | 0.819 | 39 | 65 |
| Yuan 2.0 | by paragraph | 0.717 | 0.814 | 0.850 | 0.903 | 0.806 | 0.776 | 99 | 181 |
| Yuan 2.0 | group3 | 0.673 | 0.788 | 0.814 | 0.858 | 0.763 | 0.732 | 103 | 179 |
| Yuan 2.0 | group2 | 0.646 | 0.823 | 0.858 | 0.903 | 0.778 | 0.737 | 100 | 170 |
| Yuan 2.0 | recursive500-100 | 0.726 | 0.814 | 0.832 | 0.920 | 0.811 | 0.777 | 125 | 242 |
| Qwen3 0.6B | by paragraph | 0.726 | 0.867 | 0.894 | 0.929 | 0.831 | 0.799 | 94 | 171 |
| Qwen3 0.6B | group3 | 0.673 | 0.823 | 0.850 | 0.894 | 0.787 | 0.752 | 91 | 144 |
| Qwen3 0.6B | group2 | 0.708 | 0.858 | 0.885 | 0.920 | 0.822 | 0.790 | 104 | 178 |
| Qwen3 0.6B | recursive500-100 | 0.699 | 0.823 | 0.850 | 0.903 | 0.802 | 0.770 | 108 | 200 |

### Test set: BM25

BM25 does not use the embedding model, so one row per chunking.

The best score in each column is in bold.

| chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| by paragraph | 0.761 | 0.858 | 0.894 | 0.938 | 0.849 | 0.820 | 5 | 8 |
| group3 | **0.796** | **0.920** | **0.929** | **0.965** | **0.884** | **0.858** | 5 | 6 |
| group2 | 0.761 | 0.894 | 0.920 | 0.938 | 0.858 | 0.832 | 4 | 4 |
| recursive500-100 | 0.752 | 0.876 | 0.903 | 0.938 | 0.848 | 0.819 | 4 | 5 |


### Reranking (bge-large, by paragraph)

The best score is in bold: in each column, and in each row of the question type table.

Test set:

| setup | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| hybrid, no rerank | 0.823 | 0.920 | 0.938 | 0.965 | 0.899 | 0.877 | 33 | 51 |
| rerank top 10 | **0.903** | 0.956 | 0.965 | 0.965 | 0.938 | 0.928 | 311 | 387 |
| rerank top 20 | **0.903** | **0.965** | **0.973** | **0.973** | **0.943** | **0.933** | 611 | 726 |
| rerank top 50 | 0.894 | **0.965** | **0.973** | **0.973** | 0.940 | 0.928 | 2092 | 3348 |

By question type, hit@1 / nDCG@10:

| type | questions | hybrid | top 10 | top 20 | top 50 |
|---|---|---|---|---|---|
| plot | 57 | 0.842 / 0.922 | **0.947** / 0.970 | **0.947** / **0.981** | 0.912 / 0.965 |
| detail | 37 | 0.919 / 0.960 | **0.946** / **0.980** | **0.946** / **0.980** | **0.946** / **0.980** |
| theme | 12 | 0.667 / 0.843 | 0.833 / 0.911 | 0.833 / 0.911 | **0.917** / **0.953** |

## How to run

### Run on Kaggle

Each notebook is self-contained and needs no Python file from this repository. For both, choose a **GPU T4** accelerator and turn **Internet** on.

1. Import [ingestion_pipeline.ipynb](notebooks/ingestion_pipeline.ipynb). To score the test set, upload `eval/test_set.json` as a Kaggle dataset and attach it. Use **Save Version → Save & Run All**. The output holds `snapshots/` and `<model name>.csv`.
2. Import [llm_inference.ipynb](notebooks/llm_inference.ipynb), attach the first notebook's output with **Add Input**, and run all cells. It starts vLLM, restores the snapshot and chats over the stories.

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
