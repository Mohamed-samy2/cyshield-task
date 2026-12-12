#!/usr/bin/env bash
# Convert the task 2 safetensors LoRA to GGUF for llama-server's --lora flag.
# Usage (from task3_cpu_deploy/): export/convert_lora.sh
# Runs in a throwaway container with the official llama.cpp converter at the same commit
# as the server image. Only the base model's config and tokenizer are fetched, not weights.
# Overridable: ADAPTER_DIR, BASE_MODEL_ID, OUT_DIR, LLAMA_CPP_COMMIT
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
adapter="${ADAPTER_DIR:-$root/models/adapter/genre-lora/genre}"
base="${BASE_MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
out="${OUT_DIR:-$root/models/gguf}"
commit="${LLAMA_CPP_COMMIT:-08dc1cea9}"
mkdir -p "$out"

# f16: LoRA files are small and quantizing them costs accuracy.
docker run --rm -v "$adapter:/adapter:ro" -v "$out:/out" \
  -e COMMIT="$commit" -e BASE="$base" -e OWNER="$(id -u):$(id -g)" \
  python:3.12-slim bash -euc '
    apt-get update -qq && apt-get install -qq -y git >/dev/null
    git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
    cd /tmp/llama.cpp && git checkout -q "$COMMIT"
    pip install -q --no-cache-dir --root-user-action=ignore \
      -r requirements/requirements-convert_lora_to_gguf.txt
    python convert_lora_to_gguf.py /adapter --base-model-id "$BASE" \
      --outtype f16 --outfile /out/genre-lora-f16.gguf
    chown "$OWNER" /out/genre-lora-f16.gguf
  '
ls -lh "$out/genre-lora-f16.gguf"
