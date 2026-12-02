# Task 3: CPU deployment

FastAPI service streaming over SSE, llama.cpp (GGUF, CPU) for the LLM, Qdrant for retrieval. One Compose file runs all three.

**Status:** structure only; not yet run against real models.

```
browser / client ──SSE──▶ api (FastAPI) ──▶ llama.cpp server  (base GGUF + genre LoRA)
                              └──────────▶ qdrant            (hybrid dense + BM25)
```

## Run

```bash
cp .env.example .env            # set LLAMA_MODEL_FILE / LLAMA_LORA_FILE
# GGUF files in ../models, genre list (JSON array) in ../data/processed/genres.json
docker compose up -d --build    # UI at http://localhost:8000, docs at /docs
```

Local dev: `uv sync && uv run uvicorn story_api.main:app --reload`; tests: `uv run pytest`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` `{question, history[]}` | SSE stream: `tool`, `token`, `source`, `done`, `error` |
| `POST /api/classify` `{story}` | `{genre}` (LoRA on, output restricted to the genre list) |
| `GET /api/health` | liveness |

The chat is stateless: the client sends the history back each turn.

## Where to change things

| To change | Edit |
|---|---|
| Any setting (URLs, model files, threads, limits) | `.env` (see `.env.example`), `src/story_api/config.py` |
| LLM backend (vLLM, Ollama, hosted) | implement `LLMClient` in `src/story_api/llm/`, switch `build_llm` |
| Prompts | `src/story_api/prompts/*.md` (no code change) |
| Add or edit a tool | `src/story_api/tools/` (`Tool` subclass, list it in `build_tools`) |
| Vector DB or embedder | `src/story_api/vectordb/` (`VectorStore` Protocol, switch `build_store`) |
| Chat loop / classifier logic | `src/story_api/services/` |
| SSE format | `src/story_api/api/sse.py` |
| UI | `src/story_api/static/index.html` |

## Notes

- The LoRA is selected per request by scale (chat 0, classify 1), so chat is the unmodified base model and RAM holds one model.
- `EMBEDDER_MODEL` must be the model the Qdrant collection was ingested with, and be supported by fastembed.
- llama.cpp runs with `--mlock` (model pinned in RAM; the container gets `IPC_LOCK` and unlimited memlock) and a q8_0 KV cache (`LLAMA_KV_TYPE_K/V`). Check the memory budget: mlock fails if the host cannot hold the model.
- llama.cpp divides `LLAMA_CTX` among `LLAMA_PARALLEL` slots.
- `export/`, `bench/`, `docs/` are reserved for GGUF conversion, latency benchmarks and the deployment write-up.
