# LLM server: llama.cpp on the local GPU (RTX 2060, 6GB, WSL2)

Qwen2.5-3B-Instruct (4-bit GGUF) behind an OpenAI-compatible API on port 8000.

## Requirements

Docker needs the NVIDIA Container Toolkit. Check that containers see the GPU:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

Giving WSL more memory is recommended: set `memory=12GB` under `[wsl2]` in `%UserProfile%\.wslconfig`, then run `wsl --shutdown`.

## Start (from `task1_chatbot/`)

```bash
uv run python -m chatbot.ingest.fetch_gguf   # about 2.1 GB -> ../models/<model name> (do this first)
docker compose up -d llm
docker compose logs -f llm
```
