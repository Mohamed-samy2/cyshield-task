# Task 1: Story retrieval chatbot

Ingestion and LLM inference run as Kaggle notebooks. This folder also holds the retrieval evaluation and the documents.

**Status:** the notebooks have not been run on Kaggle yet.

## Run on Kaggle

Each notebook is self-contained and needs no Python file from this repository. For both, choose a **GPU T4** accelerator and turn **Internet** on.

1. Import [ingestion_pipeline.ipynb](notebooks/ingestion_pipeline.ipynb). To score the test set, upload `eval/test_set.json` as a Kaggle dataset and attach it. Use **Save Version → Save & Run All**. The output holds `snapshots/` and `<model name>.csv`.
2. Import [llm_inference.ipynb](notebooks/llm_inference.ipynb), attach the first notebook's output with **Add Input**, and run all cells. It starts vLLM, restores the snapshot and chats over the stories.

To change the embedding model, set `EMBEDDER_REPO` in both notebooks and run ingestion again.

## Layout

| Path | Content |
|---|---|
| `eval/config.py` | Settings: model, Qdrant, chunking, reranker, dataset |
| `eval/dataset.py` | Loads the stories |
| `eval/cleaning.py` | Removes repeated paragraphs |
| `eval/chunking.py` | Chunking strategies (add a new one here) |
| `eval/embedding.py` | The embedding model |
| `eval/store.py` | Qdrant collection, writing and search, including the rerank mode |
| `eval/rerank.py` | The rerankers |
| `eval/upsert.py` | Script: dataset -> chunks -> embeddings -> Qdrant |
| `eval/retrieval_check.py` | Script: scores retrieval into `eval/results/` |
| `eval/test_set.json` | Questions with their expected stories |
| `eval/results/` | One CSV per model, chunking and reranker (`bge-base.csv` is from an older, smaller test set) |
| `docker-compose.yml` | Local Qdrant |
| `notebooks/` | The two pipelines and data exploration |
| `docs/` | [Pipeline](docs/pipeline.md), [LLM inference](docs/llm_server.md), [chat behavior](docs/api.md) |

## Decisions

| Step | Decision | Status |
|---|---|---|
| Text processing | Remove repeated paragraphs within a story | Done |
| Chunking | Split on `\n` (lines under 30 tokens are joined); every chunk carries the title, genre and chapter heading (`section`) if the story has one | Done |
| Embedding | `BAAI/bge-large-en-v1.5` on the GPU | Chosen on retrieval scores |
| Reranker | `ibm-granite/granite-embedding-reranker-english-r2` on the top 10 hybrid chunks | Chosen on retrieval scores; **still to be tested with the LLM** |
| Context | The top 5 chunks; the top 3 also get the previous and next chunk | Done |

A search: embed the question, take the top 25 chunks by meaning and the top 25 by BM25, fuse them (RRF), rerank the best 10, keep 5, then add the neighbours of the top 3.

The tables below were measured with 100 candidates from each method. Lowering it to 25 gave the same hit@1, hit@5 and hit@10 with the reranker on `section` (nDCG@10 .954 instead of .955).

### Text processing

Some stories repeat whole paragraphs, for example `254530` ("Threads Beyond Time") repeats its ending. Every later copy of a paragraph within a story is removed when the data is loaded; the downloaded dataset is not changed. This affects 20 of the 1,000 stories and removes 121 of 20,041 paragraphs (up to 54% of one story). Near-identical paragraphs are kept.

### Chunking: `section` compared with plain `merge`

bge-large and Granite, both on the cleaned text, 194 questions:

| chunking | mode | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | chunks |
|---|---|---|---|---|---|---|---|---|---|
| section | dense | 0.799 | 0.918 | 0.938 | 0.964 | 0.884 | 0.863 | 40 | 18,136 |
| section | bm25 | 0.820 | 0.887 | 0.902 | 0.933 | 0.870 | 0.858 | 4 | 18,136 |
| section | hybrid | 0.871 | 0.938 | 0.954 | 0.969 | 0.919 | 0.907 | 34 | 18,136 |
| section | hybrid+rerank | 0.943 | 0.964 | 0.969 | 0.969 | 0.955 | 0.954 | 152 | 18,136 |
| merge | dense | 0.794 | 0.918 | 0.938 | 0.964 | 0.882 | 0.860 | 41 | 18,142 |
| merge | bm25 | 0.820 | 0.881 | 0.907 | 0.938 | 0.872 | 0.859 | 3 | 18,142 |
| merge | hybrid | 0.881 | 0.943 | 0.954 | 0.969 | 0.923 | 0.913 | 35 | 18,142 |
| merge | hybrid+rerank | 0.943 | 0.964 | 0.969 | 0.969 | 0.955 | 0.954 | 152 | 18,142 |

The two are tied: only 185 stories have `Chapter`, `Part`, `Act`, `Prologue` or `Epilogue` headings. `section` is kept because the chapter heading gives the LLM more context at no cost in retrieval. A chapter is not one chunk: each line stays a chunk and repeats its chapter's heading.

By question type (`section`), hit@1 / nDCG@10:

| type | questions | hybrid | hybrid + Granite |
|---|---|---|---|
| plot | 57 | 0.877 / 0.934 | 0.930 / 0.960 |
| detail | 37 | 0.919 / 0.960 | 1.000 / 1.000 |
| middle | 27 | 1.000 / 1.000 | 1.000 / 1.000 |
| end | 26 | 1.000 / 1.000 | 1.000 / 1.000 |
| theme | 12 | 0.667 / 0.843 | 0.917 / 0.969 |
| typo | 10 | 0.300 / 0.569 | 0.800 / 0.800 |
| multi | 10 | 1.000 / 0.937 | 1.000 / 0.946 |
| unanswerable | 9 | 0.889 / 0.928 | 0.889 / 0.944 |
| title | 3 | 1.000 / 1.000 | 1.000 / 1.000 |
| id | 3 | 0.000 / 0.000 | 0.000 / 0.000 |

`id` questions score 0 with search; the chatbot answers them with a direct lookup.

**Neighbours of the top 3:** the answer text is in the top 5 passages for 0.914 of 175 questions with them and 0.903 without (`merge`: 0.920 and 0.909), for about 2,765 instead of 1,650 characters of context.

### Embedding models

`merge` chunking before text processing, Qwen3 reranker on the top 10, 194 questions:

| model | dim | dense MB | dense hit@1 | hybrid hit@1 | hybrid nDCG@10 | + rerank hit@1 | + rerank nDCG@10 | hybrid ms |
|---|---|---|---|---|---|---|---|---|
| bge-small | 384 | 28 | 0.742 | 0.835 | 0.901 | 0.923 | 0.946 | 24 |
| bge-base | 768 | 56 | 0.768 | 0.840 | 0.906 | 0.928 | 0.947 | 26 |
| **bge-large** | 1024 | 75 | 0.794 | 0.887 | 0.924 | 0.928 | 0.948 | 32 |
| Yuan 2.0 | 1024 | 75 | 0.794 | 0.861 | 0.915 | 0.923 | 0.942 | 92 |
| Jasper 600M | 2048 | 150 | 0.835 | 0.881 | 0.931 | 0.938 | 0.957 | 102 |

With a reranker the models are within about three questions of each other. bge-large has the best hybrid hit@1 and is fast. Jasper is the strongest in dense search but needs twice the index and about three times the time. bge-small is the lighter choice if the chatbot moves to CPU.

### Rerankers

bge-large, `merge` chunking before text processing, top 10 reranked, 194 questions:

| reranker | hit@1 | hit@3 | hit@5 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|
| none (hybrid only) | 0.887 | 0.933 | 0.954 | 0.924 | 0.915 | 32 | 51 |
| **Granite r2** | 0.943 | 0.964 | 0.969 | 0.955 | 0.954 | 161 | 199 |
| Qwen3-Reranker-0.6B | 0.928 | 0.964 | 0.969 | 0.948 | 0.945 | 311 | 358 |
| ms-marco-MiniLM-L12-v2 | 0.902 | 0.959 | 0.969 | 0.937 | 0.930 | 64 | 88 |
| bge-reranker-base | 0.887 | 0.964 | 0.969 | 0.931 | 0.923 | 127 | 169 |

Granite has the best hit@1 and nDCG@10 and is about twice as fast as Qwen3. Its lead over Qwen3 is about three questions.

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

`eval/test_set.json` has 209 questions, of which 194 name at least one story to find. Only the recommended setup was re-run on it: `merge` chunking, with the reranker on the top 10 hybrid chunks, for bge-large and, for comparison, Yuan 2.0. CSVs: `eval/results/q209/`.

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
| `merge` | Lines joined until a chunk has at least 30 tokens; no overlap | 18,262 | 75 |
| `group3` | Every 3 non-empty lines | 7,032 | 29 |
| `group2` | Every 2 non-empty lines | 10,273 | 42 |
| `recursive500-100` | `RecursiveCharacterTextSplitter`, 500 characters, 100 overlap | 17,193 | 70 |

Chunk counts are for bge-large; the other tokenizers give 18,251 for `merge`. The size column is points x 1024 x 4 bytes and leaves out BM25 vectors and payload.

### Summary

- **Hybrid beats dense and BM25 alone** on the test set.
- **In hybrid mode the models and chunkings are close:** hit@5 is 0.93 to 0.96 and nDCG@10 0.87 to 0.91. One question is about 0.01.
- **bge-large with `merge` is the best default:** the highest hybrid nDCG@10 and hit@1 (tied within 0.002 with Yuan `group3` on nDCG@10), at about a third of the latency of the other two models.
- **Dense search prefers the smaller chunks** (`merge`, `recursive500-100`); **BM25 prefers `group3`.**
- **Reranking is the largest single gain.** Top 10 gets nearly all of it for about 0.3 s per query.

The choice made since then is in [Decisions](#decisions).

### Test set: hybrid

| model | chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bge-large | merge | 0.850 | 0.920 | 0.938 | 0.965 | 0.908 | 0.890 | 33 | 52 |
| bge-large | group3 | 0.841 | 0.920 | 0.947 | 0.965 | 0.905 | 0.886 | 36 | 54 |
| bge-large | group2 | 0.832 | 0.920 | 0.947 | 0.956 | 0.898 | 0.879 | 37 | 54 |
| bge-large | recursive500-100 | 0.823 | 0.929 | 0.956 | 0.965 | 0.900 | 0.879 | 32 | 43 |
| Yuan 2.0 | merge | 0.761 | 0.920 | 0.938 | 0.956 | 0.870 | 0.841 | 91 | 177 |
| Yuan 2.0 | group3 | 0.841 | 0.938 | 0.956 | 0.956 | 0.907 | 0.890 | 105 | 192 |
| Yuan 2.0 | group2 | 0.779 | 0.938 | 0.947 | 0.965 | 0.885 | 0.858 | 101 | 180 |
| Yuan 2.0 | recursive500-100 | 0.796 | 0.903 | 0.956 | 0.956 | 0.882 | 0.857 | 122 | 269 |
| Qwen3 0.6B | merge | 0.823 | 0.920 | 0.956 | 0.965 | 0.900 | 0.879 | 85 | 136 |
| Qwen3 0.6B | group3 | 0.814 | 0.938 | 0.956 | 0.956 | 0.896 | 0.876 | 97 | 201 |
| Qwen3 0.6B | group2 | 0.752 | 0.929 | 0.947 | 0.965 | 0.875 | 0.845 | 97 | 185 |
| Qwen3 0.6B | recursive500-100 | 0.814 | 0.903 | 0.929 | 0.947 | 0.887 | 0.867 | 110 | 206 |

### Test set: dense

| model | chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bge-large | merge | 0.752 | 0.885 | 0.912 | 0.956 | 0.857 | 0.826 | 42 | 65 |
| bge-large | group3 | 0.699 | 0.832 | 0.876 | 0.920 | 0.812 | 0.777 | 36 | 54 |
| bge-large | group2 | 0.708 | 0.841 | 0.858 | 0.920 | 0.816 | 0.783 | 39 | 62 |
| bge-large | recursive500-100 | 0.743 | 0.894 | 0.912 | 0.947 | 0.850 | 0.819 | 39 | 65 |
| Yuan 2.0 | merge | 0.717 | 0.814 | 0.850 | 0.903 | 0.806 | 0.776 | 99 | 181 |
| Yuan 2.0 | group3 | 0.673 | 0.788 | 0.814 | 0.858 | 0.763 | 0.732 | 103 | 179 |
| Yuan 2.0 | group2 | 0.646 | 0.823 | 0.858 | 0.903 | 0.778 | 0.737 | 100 | 170 |
| Yuan 2.0 | recursive500-100 | 0.726 | 0.814 | 0.832 | 0.920 | 0.811 | 0.777 | 125 | 242 |
| Qwen3 0.6B | merge | 0.726 | 0.867 | 0.894 | 0.929 | 0.831 | 0.799 | 94 | 171 |
| Qwen3 0.6B | group3 | 0.673 | 0.823 | 0.850 | 0.894 | 0.787 | 0.752 | 91 | 144 |
| Qwen3 0.6B | group2 | 0.708 | 0.858 | 0.885 | 0.920 | 0.822 | 0.790 | 104 | 178 |
| Qwen3 0.6B | recursive500-100 | 0.699 | 0.823 | 0.850 | 0.903 | 0.802 | 0.770 | 108 | 200 |

### Test set: BM25

BM25 does not use the embedding model, so one row per chunking.

| chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| merge | 0.761 | 0.858 | 0.894 | 0.938 | 0.849 | 0.820 | 5 | 8 |
| group3 | 0.796 | 0.920 | 0.929 | 0.965 | 0.884 | 0.858 | 5 | 6 |
| group2 | 0.761 | 0.894 | 0.920 | 0.938 | 0.858 | 0.832 | 4 | 4 |
| recursive500-100 | 0.752 | 0.876 | 0.903 | 0.938 | 0.848 | 0.819 | 4 | 5 |

### Test set: best setup per question type

| type | questions | mode | best setup | hit@1 | hit@5 |
|---|---|---|---|---|---|
| plot | 57 | dense | bge-large, `recursive500-100` | 0.772 | 0.912 |
| plot | 57 | hybrid | bge-large, `merge`; Yuan 2.0, `group3` | 0.877 | 0.982 |
| detail | 37 | dense | bge-large, `group2` | 0.892 | 0.973 |
| detail | 37 | hybrid | bge-large, `group2` | 0.973 | 1.000 |
| theme | 12 | dense | Yuan 2.0, `merge`; Yuan 2.0, `group2`; Yuan 2.0, `recursive500-100` | 0.750 | 0.833 |
| theme | 12 | hybrid | Yuan 2.0, `group3`; Yuan 2.0, `recursive500-100`; Qwen3 0.6B, `group3` | 0.833 | 1.000 |
| title | 3 | dense | 8 setups tied | 1.000 | 1.000 |
| title | 3 | hybrid | 9 setups tied | 1.000 | 1.000 |
| id | 3 | dense | 12 setups tied | 0.000 | 0.000 |
| id | 3 | hybrid | 12 setups tied | 0.000 | 0.000 |
| unanswerable | 1 | dense | 12 setups tied | 0.000 | 1.000 |
| unanswerable | 1 | hybrid | 12 setups tied | 0.000 | 1.000 |

The `title`, `id` and `unanswerable` groups have 1 to 3 questions each. `id` questions score 0 everywhere: a story id is not in the indexed text, so these need a direct lookup, not search.

### Copied sentences: hybrid

| model | chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bge-large | merge | 0.930 | 1.000 | 1.000 | 1.000 | 0.974 | 0.964 | 29 | 40 |
| bge-large | group3 | 0.900 | 0.995 | 1.000 | 1.000 | 0.961 | 0.948 | 35 | 57 |
| bge-large | group2 | 0.880 | 1.000 | 1.000 | 1.000 | 0.954 | 0.938 | 38 | 56 |
| bge-large | recursive500-100 | 0.935 | 1.000 | 1.000 | 1.000 | 0.976 | 0.968 | 35 | 55 |
| Yuan 2.0 | merge | 0.945 | 1.000 | 1.000 | 1.000 | 0.979 | 0.972 | 86 | 127 |
| Yuan 2.0 | group3 | 0.885 | 1.000 | 1.000 | 1.000 | 0.956 | 0.941 | 95 | 229 |
| Yuan 2.0 | group2 | 0.900 | 1.000 | 1.000 | 1.000 | 0.962 | 0.948 | 100 | 165 |
| Yuan 2.0 | recursive500-100 | 0.940 | 1.000 | 1.000 | 1.000 | 0.977 | 0.968 | 111 | 197 |
| Qwen3 0.6B | merge | 0.945 | 1.000 | 1.000 | 1.000 | 0.979 | 0.972 | 107 | 175 |
| Qwen3 0.6B | group3 | 0.910 | 0.995 | 1.000 | 1.000 | 0.964 | 0.952 | 92 | 171 |
| Qwen3 0.6B | group2 | 0.935 | 1.000 | 1.000 | 1.000 | 0.975 | 0.966 | 87 | 163 |
| Qwen3 0.6B | recursive500-100 | 0.905 | 1.000 | 1.000 | 1.000 | 0.962 | 0.949 | 108 | 183 |

### Copied sentences: dense

| model | chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bge-large | merge | 0.765 | 0.850 | 0.870 | 0.905 | 0.834 | 0.812 | 30 | 50 |
| bge-large | group3 | 0.650 | 0.725 | 0.760 | 0.825 | 0.730 | 0.701 | 31 | 53 |
| bge-large | group2 | 0.645 | 0.760 | 0.815 | 0.870 | 0.754 | 0.718 | 33 | 53 |
| bge-large | recursive500-100 | 0.755 | 0.835 | 0.860 | 0.905 | 0.827 | 0.803 | 31 | 52 |
| Yuan 2.0 | merge | 0.795 | 0.860 | 0.885 | 0.940 | 0.861 | 0.837 | 96 | 203 |
| Yuan 2.0 | group3 | 0.615 | 0.740 | 0.805 | 0.850 | 0.730 | 0.692 | 87 | 158 |
| Yuan 2.0 | group2 | 0.710 | 0.825 | 0.845 | 0.885 | 0.801 | 0.774 | 100 | 168 |
| Yuan 2.0 | recursive500-100 | 0.750 | 0.840 | 0.875 | 0.920 | 0.831 | 0.803 | 104 | 200 |
| Qwen3 0.6B | merge | 0.795 | 0.895 | 0.925 | 0.960 | 0.879 | 0.853 | 97 | 169 |
| Qwen3 0.6B | group3 | 0.680 | 0.795 | 0.855 | 0.875 | 0.778 | 0.746 | 97 | 174 |
| Qwen3 0.6B | group2 | 0.730 | 0.825 | 0.865 | 0.905 | 0.816 | 0.788 | 84 | 155 |
| Qwen3 0.6B | recursive500-100 | 0.770 | 0.880 | 0.900 | 0.935 | 0.854 | 0.828 | 101 | 190 |

### Copied sentences: BM25

| chunking | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| merge | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 4 |
| group3 | 0.995 | 1.000 | 1.000 | 1.000 | 0.998 | 0.998 | 5 | 7 |
| group2 | 0.995 | 1.000 | 1.000 | 1.000 | 0.998 | 0.998 | 4 | 5 |
| recursive500-100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 4 |

### Reranking (bge-large, `merge`)

Test set:

| setup | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| hybrid, no rerank | 0.823 | 0.920 | 0.938 | 0.965 | 0.899 | 0.877 | 33 | 51 |
| rerank top 10 | 0.903 | 0.956 | 0.965 | 0.965 | 0.938 | 0.928 | 311 | 387 |
| rerank top 20 | 0.903 | 0.965 | 0.973 | 0.973 | 0.943 | 0.933 | 611 | 726 |
| rerank top 50 | 0.894 | 0.965 | 0.973 | 0.973 | 0.940 | 0.928 | 2092 | 3348 |

By question type, hit@1 / nDCG@10:

| type | questions | hybrid | top 10 | top 20 | top 50 |
|---|---|---|---|---|---|
| plot | 57 | 0.842 / 0.922 | 0.947 / 0.970 | 0.947 / 0.981 | 0.912 / 0.965 |
| detail | 37 | 0.919 / 0.960 | 0.946 / 0.980 | 0.946 / 0.980 | 0.946 / 0.980 |
| theme | 12 | 0.667 / 0.843 | 0.833 / 0.911 | 0.833 / 0.911 | 0.917 / 0.953 |

Copied sentences:

| setup | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | MRR@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| hybrid, no rerank | 0.935 | 1.000 | 1.000 | 1.000 | 0.975 | 0.967 | 32 | 52 |
| rerank top 10 | 0.950 | 0.990 | 1.000 | 1.000 | 0.979 | 0.971 | 311 | 353 |
| rerank top 20 | 0.940 | 0.985 | 0.995 | 1.000 | 0.973 | 0.964 | 606 | 719 |
| rerank top 50 | 0.935 | 0.985 | 0.990 | 0.995 | 0.967 | 0.958 | 2399 | 3987 |

- Top 10 cannot change hit@10, because it only reorders the chunks already at the top.
- Top 50 is no better than top 20 and is about 3.4 times slower.
- The `hybrid, no rerank` row comes from the top-10 run. Its hit@1 moved between 0.823 and 0.850 across runs on the same collection, so the reranker's gain is about +0.05 to +0.08, not one exact figure.

### Limits

- **Small test set:** 194 scorable questions (113 for the wider comparison). The 95% interval on a hit rate near 0.95 is about +/-4 points.
- **Question quality:** 149 of the 209 questions (`q061` onwards) were written by an AI assistant and then reviewed by the project author. Many stories are similar, so some questions may fit more than one story.
- **Retrieval only:** the quality of chatbot answers is not measured.
- **Latency** is from one laptop GPU, one query at a time.
- **Not tried:** semantic chunking, sentence-window retrieval, parent-child chunking.

### Reproduce

Run from `task1_chatbot/` with Qdrant up. Use a separate collection for each model and chunking.

```bash
export EMBEDDER_REPO=BAAI/bge-large-en-v1.5
export QUERY_PREFIX="Represent this sentence for searching relevant passages: "   # empty for Yuan and Qwen3
export CHUNK_STRATEGY=merge              # section | merge | group | recursive
export QDRANT_COLLECTION=stories_bge-large
uv run --group eval python eval/upsert.py            # rebuilds the collection
uv run --group eval python eval/retrieval_check.py   # writes eval/results/

# The defaults are the decided setup (section, bge-large, Granite, top 10).
# group: LINES_PER_CHUNK=2 or 3.  recursive: CHUNK_CHARS=500 CHUNK_OVERLAP=100
# other reranker: RERANKER_REPO=Qwen/Qwen3-Reranker-0.6B.  none: RERANKER_REPO=
```

`pyproject.toml` takes torch from the CUDA 12.9 index to match this machine's driver. Change or remove that entry on other hardware.

## Local use

```bash
docker compose up -d --wait   # Qdrant on localhost:6333
uv sync                       # data exploration notebook
uv run ruff check
uv run --group eval --env-file .env python eval/upsert.py            # rebuilds the collection
uv run --group eval --env-file .env python eval/retrieval_check.py   # the collection must already be loaded
```

The earlier FastAPI and Docker version is in git history (commit `81f6289`).
