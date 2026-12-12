# Task 3: CPU deployment

FastAPI service streaming over SSE, llama.cpp (GGUF, CPU) for the LLM, Qdrant for retrieval. One Compose file runs all three.

```
browser / client ──SSE──▶ api (FastAPI) ──▶ llama.cpp   Qwen3-4B-Instruct-2507 Q4_K_M + genre LoRA
                            │  llama.cpp x2: bge-small and Granite reranker (GGUF)    
                            └──────────────▶ qdrant      hybrid dense + BM25
```

<!-- STATUS -->

## Run

Needs Docker with Compose, and `data/raw/1k_stories_100_genre.csv` is only needed for the benchmarks.

```bash
cd task3_cpu_deploy
cp .env.example .env

# 1. base model (2.5 GB)
mkdir -p ../models/gguf ../models/hf
curl -L -o ../models/gguf/qwen3-4b-instruct-2507-q4_k_m.gguf \
  https://huggingface.co/yuko29hu/Qwen3-4B-Instruct-2507-Q4_K_M-GGUF/resolve/ec3821c4a649ff0e21ea755fa0e78ec9d93e7f0a/qwen3-4b-instruct-2507-q4_k_m.gguf
echo "01217501dd8c6741c544c32eb0d18b08e27b95475e1270e955da707fa2821e2c  ../models/gguf/qwen3-4b-instruct-2507-q4_k_m.gguf" | sha256sum -c

# 2. genre LoRA -> GGUF
export/convert_lora.sh

# 3. build the collection (the embedding and reranking models download on first start)
docker compose --profile tools build ingest
docker compose --profile tools run --rm ingest

# 4. serve
docker compose up -d --build --wait     # UI at http://localhost:8000, docs at /docs
curl http://localhost:8000/api/health
```

Ports are bound to localhost only: API 8000, Qdrant 6335 (6333 is left to task 1). The collection lives in the `story-task3_qdrant-data` volume. If your user id is not 1000, set `APP_UID` and `APP_GID`.

Local dev: `uv sync && uv run pytest`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` `{question, history[]}` | SSE stream: `tool`, `token`, `source`, `done`, `error` |
| `POST /api/classify` `{story}` | `{genre, confidence}` (LoRA on, output restricted to the 99 genres) |
| `GET /api/health` | 200 if llama.cpp and the collection answer, else 503 |

The chat is stateless. The history a client sends back holds only each question and its final answer: no tool calls, no tool results, and no text written before a tool call (a client drops the tokens it has when a `tool` event arrives). Within one turn the tool messages stay, so the model sees the results.

## How it works

| Step | Choice |
|---|---|
| LLM | Qwen3-4B-Instruct-2507, Q4_K_M, the base model of the adapter |
| Adapter | `models/adapter/genre-lora`, converted to an f16 GGUF (64 MB). Chosen per request by scale: chat 0 (base model), classify 1 |
| Classify prompt | System prompt, user template, label list and the 4096-token truncation are read from the adapter's `classifier_config.json`; a GBNF grammar restricts the output to the labels |
| Retrieval | Task 1's decisions: repeated paragraphs removed, `section` chunks with chapter headings, 25 dense + 25 BM25 candidates fused with RRF, the best 10 reranked, 5 kept, the top 3 with their neighbours |
| Embedder | `ChristianAzinn/bge-small-en-v1.5-gguf:Q8_0`, query prefix, llama.cpp `--embeddings` |
| Reranker | `Pauliehedron/granite-embedding-reranker-english-r2-GGUF:F16`, llama.cpp `--reranking` |
| First question | A tool call is required (`tool_choice=required`), so it is never answered from memory |

`best_adapter/genre` and `genre-lora/genre` are byte-identical (same MD5 for weights and config). The notebook saves the best validation epoch to `best_adapter`, reloads it, and exports it as `genre-lora` with the tokenizer and `classifier_config.json`; `genre-lora` is used.

### CPU optimizations

- 4-bit (Q4_K_M) LLM, memory-mapped; `--no-repack` so llama.cpp does not keep a second copy of the weights.
- q8_0 KV cache with flash attention; one unified cache of `LLAMA_CTX` tokens shared by the slots; prompt cache capped (llama.cpp's default is 8 GB).
- Prompt caching for chat (the system prompt and tool definitions are not re-read each turn).
- Every model is a GGUF file served by llama.cpp: no image has torch.
- Tool text per turn capped at 8,000 characters, to keep prompts short.

## Where to change things

| To change | Edit |
|---|---|
| Any setting (URLs, model files, threads, limits) | `.env` (see `.env.example`), `src/story_api/config.py` |
| LLM backend (vLLM, Ollama, hosted) | implement `LLMClient` in `src/story_api/llm/`, switch `build_llm` |
| Chat prompt | `src/story_api/prompts/chat_system.md` |
| Add or edit a tool | `src/story_api/tools/` (`Tool` subclass, list it in `build_tools`) |
| Vector DB, embedder, reranker | `src/story_api/vectordb/` |
| Chat loop / classifier logic | `src/story_api/services/` |

<!-- RESULTS -->
