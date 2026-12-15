#!/usr/bin/env bash
# Download what the CPU stack needs from Hugging Face, and check each file against a pinned SHA-256:
#   - the Qwen3-4B-Instruct-2507 Q4_K_M base model (2.4 GB)
#   - the genre LoRA as a GGUF (66 MB) and its classifier_config.json, from the adapter repository
# Usage (from task3_cpu_deploy/): export/download_models.sh
# Files that are already there and match are skipped. To build the LoRA from your own trained
# adapter instead, use export/convert_lora.sh.
# Overridable: HF_ADAPTER_REPO (also read from .env), MODELS_DIR
set -euo pipefail

cd "$(dirname "$0")/.."
repo="${HF_ADAPTER_REPO:-$(sed -n 's/^HF_ADAPTER_REPO=//p' .env 2>/dev/null | tail -1)}"
repo="${repo:-mohamedsamyy/qwen3-genre-adapter}"
models="${MODELS_DIR:-../models}"

fetch() { # url, destination, sha256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet 2>/dev/null; then
    echo "ok (already there): $2"; return
  fi
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --quiet || { rm -f "$2.part"; echo "checksum mismatch: $1" >&2; exit 1; }
  mv "$2.part" "$2"
  echo "downloaded: $2"
}

fetch "https://huggingface.co/yuko29hu/Qwen3-4B-Instruct-2507-Q4_K_M-GGUF/resolve/ec3821c4a649ff0e21ea755fa0e78ec9d93e7f0a/qwen3-4b-instruct-2507-q4_k_m.gguf" \
  "$models/gguf/qwen3-4b-instruct-2507-q4_k_m.gguf" \
  01217501dd8c6741c544c32eb0d18b08e27b95475e1270e955da707fa2821e2c
fetch "https://huggingface.co/$repo/resolve/main/genre-lora-f16.gguf" \
  "$models/gguf/genre-lora-f16.gguf" \
  01842a5571e5440cf7ad280fbaed7fd6e3fc233dd39c2a42f6db514f1c038b17
fetch "https://huggingface.co/$repo/resolve/main/adapter/genre-lora/classifier_config.json" \
  "$models/adapter/genre-lora/classifier_config.json" \
  a21f8d2fbcb66133627ce179ee2daf13d91a664985dc8f4c9d544e558c5bab85
