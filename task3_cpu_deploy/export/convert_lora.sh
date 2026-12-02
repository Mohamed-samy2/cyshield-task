#!/usr/bin/env bash
# Convert the task 2 safetensors LoRA to GGUF for llama-server's --lora flag.
# Usage (from task3_cpu_deploy/): export/convert_lora.sh
# Overridable: LLAMA_CPP_DIR, ADAPTER_DIR, BASE_MODEL_ID, OUT_FILE, OUT_TYPE
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
llama_cpp="${LLAMA_CPP_DIR:-$root/llama.cpp}"
adapter="${ADAPTER_DIR:-$root/models/adapter}"
# Only the base model's config and tokenizer are fetched, not its weights.
base="${BASE_MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
out="${OUT_FILE:-$root/models/gguf/genre-lora-f16.gguf}"
type="${OUT_TYPE:-f16}"  # keep f16: LoRA files are small and quantizing them costs accuracy

uv run --no-project --python 3.12 \
  --with-requirements "$llama_cpp/requirements/requirements-convert_lora_to_gguf.txt" \
  python "$llama_cpp/convert_lora_to_gguf.py" "$adapter" \
  --base-model-id "$base" --outtype "$type" --outfile "$out"

ls -lh "$out"
