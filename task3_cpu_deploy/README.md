# Task 3: CPU deployment

FastAPI service streaming over SSE, llama.cpp (GGUF, CPU) for the LLM, Qdrant for retrieval. One Compose file runs all three.

```
browser / client ──SSE──▶ api (FastAPI) ──▶ llama.cpp   Qwen3-4B-Instruct-2507 Q4_K_M + genre LoRA
                            │  llama.cpp x2: bge-small and Granite reranker (GGUF)
                            └──────────────▶ qdrant      hybrid dense + BM25
```

## Summary

Everything runs on CPU, but **it is not fast**: a classification takes about 40 s and a chat answer 30 to 70 s on a 6-core laptop. Reading the prompt is what costs the time.

| | GPU (tasks 1 and 2) | CPU (this deployment) |
|---|---|---|
| classification time | about 2 s | about 40 s |
| chat, first token (median) | 1 to 2 s | about 42 s |
| classification accuracy, 100 test stories | 0.68 (4-bit), 0.64 (vLLM fp16) | **0.70** (Q4_K_M) |
| retrieval, top story correct, 194 questions | 0.928 (bge-large) | 0.938 (bge-small) |

The retrieval rows use different chunking, so they show that the smaller embedder lost nothing overall, not that it is better. Chat answers on CPU are **much worse than on GPU** on a 20-question check (see [Chat answers](#chat-answers-ragas-20-questions)). A comparison with Qwen2.5-3B (faster, 6 points less accurate on CPU) is [below](#comparison-with-qwen25-3b).



## Run

Needs Docker with Compose and about 8 GB of free RAM. Nothing else: **one command downloads the models, builds the collection and starts everything.**

```bash
cd task3_cpu_deploy
docker compose up -d --build --wait     # UI at http://localhost:8000, docs at /docs
curl http://localhost:8000/api/health
```

The first start takes a while (about 3 GB of downloads, then the embedding of the 1,000 stories on CPU); later starts take under a minute. It runs these steps in order:

| Step | Service | What it does |
|---|---|---|
| 1 | `models` | downloads the Qwen3-4B base model (2.4 GB) and, from [mohamedsamyy/qwen3-genre-adapter](https://huggingface.co/mohamedsamyy/qwen3-genre-adapter), the genre LoRA as a GGUF (66 MB) and `classifier_config.json` into `../models`, each checked against a SHA-256; files already there are skipped |
| 2 | `embed`, `rerank`, `qdrant` | the embedding and reranking models download on first start into the `llama-cache` volume |
| 3 | `ingest` | downloads the dataset, cleans and chunks it, embeds it and fills Qdrant. It does nothing if the collection already holds all 1,000 stories. Rebuild with `FORCE_REINGEST=1 docker compose run --rm ingest` |
| 4 | `llama`, `api` | the LLM server with the LoRA, then the API |

Settings are optional: every one has a default in the compose file or in `src/story_api/config.py`. To change any, `cp .env.example .env` and edit it (`.env.example` lists them, including `HF_ADAPTER_REPO`, the repository of the adapter). To use your own trained adapter, run `export/convert_lora.sh` and put the result in `../models/gguf`. To fetch the models without Docker: `python3 export/download_models.py`.

Ports are bound to localhost only: API 8000, Qdrant 6335 (6333 is left to task 1). The collection lives in the `story-task3_qdrant-data` volume. If your user id is not 1000, set `APP_UID` and `APP_GID`.

Local dev: `uv sync && uv run pytest`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` `{question, history[]}` | SSE stream: `tool`, `token`, `source`, `done`, `error` |
| `POST /api/classify` `{story}` | `{genre, confidence}` (LoRA on, output restricted to the 99 genres) |
| `GET /api/health` | 200 if llama.cpp and the collection answer, else 503 |

The chat is stateless. The history a client sends back holds only each question and its final answer: no tool calls, no tool results, and no text written before a tool call (a client drops the tokens it has when a `tool` event arrives). Within one turn the tool messages stay, so the model sees the results. The web page sends only the last 2 questions with their answers.

## How it works

| Step | Choice |
|---|---|
| LLM | Qwen3-4B-Instruct-2507, Q4_K_M, the base model of the adapter |
| Adapter | from the Hugging Face repository above as an f16 GGUF (66 MB; converted from `genre-lora` with `export/convert_lora.sh`). Chosen per request by scale: chat 0 (base model), classify 1 |
| Classify prompt | System prompt, user template, label list and the 4096-token truncation are read from the adapter's `classifier_config.json`; a GBNF grammar restricts the output to the labels |
| Retrieval | Task 1's decisions: repeated paragraphs removed, `section` chunks with chapter headings, 15 dense + 15 BM25 candidates fused with RRF, the best 8 reranked, 5 kept, the top one with its neighbours |
| Embedder | `ChristianAzinn/bge-small-en-v1.5-gguf` (Q4_K_M measured; `.env.example` has Q8_0), query prefix, llama.cpp `--embeddings` |
| Reranker | `Pauliehedron/granite-embedding-reranker-english-r2-GGUF` (Q4_K_M measured; `.env.example` has F16), llama.cpp `--reranking` |
| Tool use | `tool_choice=auto`. The prompt tells the model to look every story question up first. If, on a first question, it makes no tool call anyway, the service runs `search_stories` with the question itself |

`best_adapter/genre` and `genre-lora/genre` are byte-identical (same MD5 for weights and config). The notebook saves the best validation epoch to `best_adapter`, reloads it, and exports it as `genre-lora` with the tokenizer and `classifier_config.json`; `genre-lora` is used.

### CPU optimizations

| Technique | What it does | Measured effect |
|---|---|---|
| Q4_K_M quantization of the LLM | 4-bit weights, 2.5 GB on disk | makes CPU serving possible; accuracy above |
| GGUF and llama.cpp for every model | no image contains torch | small images and memory use |
| One LLM for both tasks | the genre LoRA (66 MB) is switched on per request | no second model in RAM; no speed cost (table below) |
| `--no-repack` | keeps one copy of the weights | 0.3 GiB instead of 2.1 GiB, same speed |
| q4_0 KV cache, flash attention | smaller attention cache | same speed as q8_0; accuracy effect not measured on its own |
| Prompt caching | the system prompt and tool definitions are not re-read | follow-up reads can be 24 to 52 tokens instead of 500 or more |
| Lighter retrieval | 15 candidates, 8 reranked, 1 expanded, Q4 embedder and reranker | search 1144 ms to 908 ms, same top-1 accuracy |
| Shorter prompts | 5 stories per genre page, tool text capped per turn (`TOOL_BUDGET_CHARS`) | not measured on its own |
| One request at a time (`LLAMA_PARALLEL=1`) | requests queue instead of sharing the CPU | overlapping requests had slowed writing to as little as 0.7 tokens/s |
| Grammar-constrained classification | the output can only be a genre name | about 3 tokens to generate |
| Token streaming (SSE) | the answer appears as it is written | helps only after the prompts are read |


## Latency

### How it was measured

- **Machine:** Intel i7-10750H (6 cores, 12 threads), WSL2 with 10 GB RAM, no GPU.
- **Settings:** `LLAMA_CTX=6144`, `LLAMA_THREADS=6`, `LLAMA_PARALLEL=1`, q4_0 KV cache, `mmap`, `LLAMA_CACHE_RAM_MB=512`, `LLAMA_MEM_LIMIT=4g`, `TOOL_BUDGET_CHARS=3000`, `MAX_HISTORY_CHARS=4000`, `LLM_MAX_TOKENS=1024`, Q4_K_M embedder and reranker. `.env.example` has other defaults.
- **Method:** requests through the API, one at a time. Chat time runs from sending the question to the first token of the final answer, and to the end of the stream.

### Results

A small sample: two stories of median length and four questions.

| request | runs (seconds) | median |
|---|---|---|
| classification (about 1,220 tokens) | 39.4, 43.3 | 41 |
| chat, first token | 55.9, 43.5, 41.3, 29.1 | 42 |
| chat, full answer | 57.2, 44.8, 70.6, 30.3 | 51 |
| search alone (embed, hybrid search, rerank; 194 queries) | p95 1.08 | 0.91 |

Over all 100 test stories (lengths vary):

| classification | median | p95 |
|---|---|---|
| all 100 stories | 45 s | 73 s |
| the 80 stories timed with nothing else running | 42 s | 73 s |

An adapter conversion used the CPU while stories 40 to 59 ran, which slowed them (median 51 s).

### Where the time goes

Through the API, llama.cpp **read 20 to 37 tokens/s and wrote 7 to 8 tokens/s**. A classification reads about 1,220 tokens and writes 3, so nearly all of its time is reading. A chat answer reads several prompts of 500 to 800 tokens: one to choose a tool, one with the tool's results.

llama.cpp alone, on a fixed 562-token prompt, changing one setting at a time:

| setting | read, tokens/s | write, tokens/s |
|---|---|---|
| 6 threads, `--no-repack`, q4_0 KV | 44 to 50 | 10.0 to 10.4 |
| without `--no-repack` | 42 to 44 | 10.2 to 10.4 |
| 4 threads | 33 to 35 | 9.1 to 9.7 |
| 8 threads | 41 to 43 | 9.7 to 9.9 |
| 12 threads | 46 to 47 | 6.9 to 10.4 |
| q8_0 KV | 42 to 44 | 10.0 to 10.6 |
| LoRA loaded and applied | 45 to 46 | 9.8 to 9.9 |

Six threads, one per physical core, is the right setting. No server option made a large difference.

### Under load

This load test ran **before** the retrieval and prompt changes, with other server settings. For 1, 2 and 4 users it was repeated with the current settings in the [comparison with Qwen2.5-3B](#comparison-with-qwen25-3b) (Qwen3 first token 24, 77 and 257 s); the 8-user row has not been repeated.

| users | first token, median | full answer, median | failed |
|---|---|---|---|
| 1 | 33 s | 63 s | 0 |
| 2 | 60 s | 117 s | 0 |
| 4 | 196 s | 230 s | 0 |
| 8 | 363 s | 365 s | 2 requests: context size exceeded |

One instance serves one user at a time. More users only lengthen the wait.

## Accuracy against speed

### Classification

The 100 held-out test stories of task 2, through the API:

| predictions | correct |
|---|---|
| **CPU, Q4_K_M** | **70** |
| GPU training run, 4-bit bitsandbytes | 68 |
| GPU serving, vLLM fp16 | 64 |

**No accuracy was lost on CPU.** The two runs gave the same genre for 76 stories. The CPU run was right where the GPU run was wrong on 9 stories, and the reverse on 7, so the 2-point difference is within chance and not an improvement.

The same adapter was trained on a 4-bit (bitsandbytes) base and runs here on a Q4_K_M base. These are different quantizations, so predictions can differ for some stories.

Cutting long stories is faster but less accurate. On 22 test stories longer than 1,024 tokens:

| story limit | correct | median time |
|---|---|---|
| 4,096 tokens (kept) | 17 of 22 | 55 s |
| 1,024 tokens | 15 of 22 | 36 s |

That test ran with the earlier settings. The limit stays at 4,096; 22 stories are too few to size the loss precisely.

### Chat answers (RAGAS, 20 questions)

Task 1's four RAGAS metrics, on 20 of its 188 answerable questions (2 of each of the 10 question types, fixed seed), answered by the CPU deployment and judged by the same Qwen3-4B on CPU ([bench/ragas_cpu.py](bench/ragas_cpu.py), results in `bench/results/ragas_cpu_*.csv`). The full set would have taken about 20 hours.

| metric | GPU, 188 questions | CPU, 20 questions |
|---|---|---|
| Faithfulness | 0.81 | 0.69 (16 scored) |
| Context precision | 0.90 | 0.54 |
| Context recall | 0.89 | 0.53 |
| Factual correctness (F1) | 0.17 | 0.29 (18 scored) |
| Answer names an expected story | 87% | 55% (11 of 20) |

**These are worse, and the cause is not found.** 7 of the 20 answers were "I couldn't find that in the stories." On 4 of those the model did not stop: it wrote an invented follow-up question after the answer (`...stories.user Which stories feature...`) and ran to the 1,024-token limit, taking over 130 s. Across the 13 answers that did give a story, faithfulness is 0.84, context precision 0.75 and recall 0.81.

What is known:
- The same question went wrong in different ways on different runs: a tool call for a story nobody asked about, and then a loop of one repeated character. A `q8_0` KV cache instead of `q4_0` did not fix it, so the KV cache is not the cause.
- The GPU run used a larger tool budget (16,000 characters, against 3,000 here), a longer history limit, and unquantized-KV vLLM serving. Which of these, or the Q4_K_M weights, or the CPU prompt settings, explains the gap has **not** been tested.
- With 20 questions (2 per type), the figures are rough. The judge is also the model that wrote the answers. The contexts are the text of the cited stories, because the API does not return the tool text, so the context scores are not exactly task 1's.

**A change made after this run, spot-checked but not re-scored.** The scores above come from the first version, which forced a tool call (`tool_choice=required`) on a first question. The model then sometimes called a tool for a story nobody asked about. The current version leaves the choice to the model and, if it makes no call on a first question, searches with the question. The system prompt is shorter and friendlier. On the 7 questions above that were answered "not found", 4 now get an answer from the right story (for example, "How old is the MI6 agent Alexander Black?" now answers "late forties", as the reference does) and 3 do not. The runaway answers did not recur in these 8 requests. A full re-score would take about 2 hours, so it has not been done.

A greeting or thanks on its own (for example "Hi there!") is answered without a search. The system prompt no longer lists the genres. Known problem: for "Summarize story 380456" the model made the right `get_story` call and still answered "not found"; the cause is not found.

Treat the CPU chat as **not yet production quality**.

### Retrieval

194 questions from the Task 1 test set:

| setup | hit@1 | hit@5 | nDCG@10 | search, median |
|---|---|---|---|---|
| before tuning: 25 candidates, 10 reranked | 0.938 | 0.959 | 0.950 | 1144 ms |
| **current: 15 candidates, 8 reranked** | **0.938** | **0.959** | **0.950** | **908 ms** |
| without the reranker (measured before tuning) | 0.809 | 0.954 | 0.895 | 28 ms |

The reranker stays. It costs under 1 s of a 40 s answer and puts the right story first far more often. The collection was not rebuilt for the current measurement. Expanding only the top hit gives the model less surrounding text; its effect on answers is not measured.

## Comparison with Qwen2.5-3B

Qwen2.5-3B-Instruct (Q4_K_M, with its own genre adapter from task 2) was served and measured the same way. **Qwen3-4B stays the deployed model:** Qwen2.5 is faster but less accurate on CPU. The code that serves Qwen2.5 is on branch `002-task3-qwen25`; the raw results are in `bench/results/compare/` and `bench/results/qwen2.5/`.

| CPU only | Qwen3-4B (deployed) | Qwen2.5-3B |
|---|---|---|
| classification accuracy, 100 test stories | **0.70** | 0.64 |
| the same adapter on GPU (task 2 training run) | 0.68 | 0.73 |
| classification time, median | 43 s | **27 s** |
| chat, first token, median, 1 user | 24 s | **18 s** |
| chat, full answer, median, 1 user | 129 s | **23 s** |
| chat, first token, 2 users | 77 s | **44 s** |
| chat, first token, 4 users | 257 s | **78 s** |
| read, tokens/s (median) | 25 | **43** |
| write, tokens/s (median) | 8 | **12** |
| llama container memory after the test | 1.5 GiB | **0.9 GiB** |
| model file | 2.4 GB | **2.1 GB** |

No request failed with either model.

**Accuracy.** Qwen2.5 was the better model on GPU but loses 9 points on CPU, while Qwen3 loses none. Against its GPU run, Qwen2.5 is right on 3 stories where the GPU run was wrong, and wrong on 12 where it was right. The cause has not been investigated. One possibility is a mismatch between the 4-bit (bitsandbytes) training base and the Q4_K_M base; a higher-precision GGUF on the same 100 stories would test it.

**Speed.** Qwen2.5 is a smaller model, so it reads 1.7 times and writes 1.5 times faster. It also **writes much shorter answers**: 4,460 tokens against 13,253 for the same requests, which explains most of the gap in full-answer time. Whether its shorter answers are as good has not been measured.

**Caveats.**
- The comparison ran both models with a q8_0 KV cache, 12 requests with one user and 8 with two or four, so the times are approximate.
- Qwen2.5 **cannot use a q4_0 KV cache**: confidences fell to near zero, chat answers were garbled and tool calls broke. Qwen3 works with q4_0, the setting used for its accuracy figure above.
- Qwen2.5's CPU accuracy was measured with q8_0. Qwen3's 0.70 was measured with q4_0.
- Retrieval does not depend on the LLM, so it was not repeated.
- The Qwen3 chat times here (24 s to the first token, 129 s for the full answer) differ from the table in [Latency](#results) (42 s and 51 s). That table is 4 questions about 2 stories with a q4_0 KV cache; this one is 12 shuffled test questions with q8_0, some needing several tool rounds and long answers. Both are small samples, so read the chat times as a range, 24 to 42 s to the first token.

## Resources

| container | memory seen | limit |
|---|---|---|
| llama | 0.4 to 0.5 GiB at first, 1.5 GiB after the load test, plus the 2.4 GB model in the page cache | 4 GB |
| api | 115 to 140 MiB | 512 MiB |
| qdrant | 130 to 250 MiB | 768 MiB |
| reranker | 70 to 170 MiB | 1 GiB |
| embedder | 20 to 50 MiB | 512 MiB |

- **CPU:** about 6 cores busy while the LLM works, close to idle otherwise.
- **RAM:** plan for 8 GB. **Disk:** 2.6 GB of LLM files, plus the small models, images and index.
- **What went wrong:** `mmap+mlock`, a 4 GB prompt cache and a 6 GB limit on this 10 GB machine, with development tools also running, got `llama-server` killed for lack of memory. Use `mlock` and a large cache only with RAM to spare.

## Deployment

**In place:** Compose with pinned images and pinned model files, health checks, automatic restarts, memory limits, settings in `.env`, and interfaces for swapping the LLM server or vector database.

**Needed before production:**

- **Access:** ports are bound to localhost and there is no authentication. Put a reverse proxy with TLS, authentication and rate limits in front.
- **Queueing:** cap the queue and answer "busy" early, as waits grow with every user.
- **Errors:** when `llama-server` dies or times out, the API returns HTTP 500. It should return 503 with a retry hint.
- **Scaling:** the API keeps no chat state, so run more `llama-server` instances behind a load balancer, each with its own cores, sharing one Qdrant. Threads beyond the physical cores do not help.
- **Monitoring:** request latency, queue length, tokens per second, memory and restarts.
- **Updates:** rebuild the collection with `ingest` when the data or embedder changes (it deletes the old one first, so build into a new collection for no downtime).

## If latency had to be much lower

Time is roughly `tokens read / read speed + tokens written / write speed`, so there are several levers. None of these has been measured.

1. **Read less.** A smaller tool budget, fewer search results, and skipping the lookup when the answer is already in the history.
2. **Use a smaller model.** A 1 to 2 billion parameter model should be a few times faster. It needs a new adapter, and both tasks must be re-tested.
3. **Classify without an LLM.** A classifier on the embeddings would answer in under a second. Its accuracy is unknown.
4. **Use better hardware.** A server CPU with more memory channels and AVX-512 or AMX would read and write faster.

**The limit:** with this model on this CPU, a 1,220-token classification cannot go much below 27 s, which is 1,220 tokens at the best measured 45 tokens/s. Getting to a few seconds needs a different model or different hardware.

## Where to change things

| To change | Edit |
|---|---|
| Any setting (URLs, model files, threads, limits) | `.env` (see `.env.example`), `src/story_api/config.py` |
| LLM backend (vLLM, Ollama, hosted) | implement `LLMClient` in `src/story_api/llm/`, switch `build_llm` |
| Chat prompt | `src/story_api/prompts/chat_system.md` |
| Add or edit a tool | `src/story_api/tools/` (`Tool` subclass, list it in `build_tools`) |
| Vector DB, embedder, reranker | `src/story_api/vectordb/` |
| Chat loop / classifier logic | `src/story_api/services/` |
