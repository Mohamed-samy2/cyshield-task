# Implementation Plan: Story Dataset AI System

**Branch**: `001-story-ai-system` | **Date**: 2026-11-30 | **Spec**: [spec.md](spec.md)

> **Superseded in part (2026-12-01, research.md D13):** the API is Python (FastAPI + LangChain), not Rust, and each task folder is its own project. Rust tasks and root-level paths below are out of date.

**Input**: Feature specification from `/specs/001-story-ai-system/spec.md`

## Summary

One shared open LLM (Qwen2.5-3B-Instruct class) powers both a grounded story chatbot (RAG) and a 100-genre classifier. Classification is a LoRA/QLoRA adapter that emits the genre label; chat requests run with no adapter, so chat behavior is the unmodified base by construction, and a before/after QA review backs this up. Training and evaluation run in Python notebooks on a rented 24GB GPU, tracked in local MLflow. Serving is a Rust (axum) API that routes queries, retrieves from local Qdrant (hybrid search plus metadata filters), embeds with ONNX (bge-base) in-process via `ort`, and calls an OpenAI-compatible LLM server: vLLM on GPU, llama.cpp (GGUF int4) on CPU. Each task has its own Docker Compose file.

## Technical Context

**Language/Version**: Python 3.11 (data, training, eval, notebooks); Rust stable 1.8x (API and inference orchestration)

**Primary Dependencies**:
- Python: `datasets`, `transformers`, `peft`, `trl`, `bitsandbytes`, `mlflow`, `scikit-learn`, `optimum`/`onnxruntime`, `qdrant-client`, `llama.cpp` tooling for GGUF conversion/quantization
- Rust: `axum`, `tokio`, `reqwest`, `ort`, `tokenizers`, `qdrant-client`, `serde`, `tracing`
- Services: vLLM (GPU), llama.cpp server (CPU), Qdrant (local), MLflow (local)

**Storage**: Qdrant (local volume) for story chunks/payloads; MLflow file/SQLite store in `data/mlflow`; raw and processed dataset files under `data/`

**Testing**: `pytest` (data prep, eval metrics, ingestion), `cargo test` (router, sparse encoder parity, API contract), compose-based smoke tests per task

**Target Platform**: Linux containers. Dev machine: WSL2, RTX 2060 6GB, 12 threads, 7GB RAM. Training: rented 24GB GPU. Task 3: CPU-only container.

**Project Type**: Multi-component ML system (Python training/eval + Rust web service + infra containers)

**Performance Goals**: CPU chat first token <= 3s median; CPU classification <= 2s median (initial targets, adjust after measuring)

**Constraints**: Combined GPU memory for chat + classifier <= 24GB (Tasks 1+2); dev host has only 6GB RAM and 6GB VRAM, so the local stack must stay small (4-bit models, short context, int8 embeddings)

**Scale/Scope**: 1,000 stories, 100 genres (about 10 per genre), single-user load

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

`.specify/memory/constitution.md` is still the unfilled template, so there are no ratified gates. Working principles applied instead: test what is measurable, keep components independently runnable per task, and document every decision. **Result: PASS (vacuous).** Recommend running `/speckit-constitution` if you want enforceable gates.

Post-design re-check: PASS. No violations, so no entries in Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/001-story-ai-system/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── api.openapi.yaml
└── tasks.md             # created by /speckit-tasks
```

### Source Code (repository root)

```text
data/
├── raw/                    # HF dataset snapshot (read-only)
├── processed/              # splits, chunks, label map, QA eval set
├── qdrant/                 # Qdrant volume
└── mlflow/                 # MLflow store + artifacts

notebooks/                  # exploratory + report notebooks, one per task
├── 00_data_exploration.ipynb
├── 01_chatbot_retrieval.ipynb
├── 02_classifier_training.ipynb
└── 03_cpu_benchmarks.ipynb

task1_chatbot/
├── ingest/                 # chunking, embeddings, Qdrant load (Python)
├── eval/                   # QA set + manual review sheet + retrieval metrics
├── docs/                   # architecture, decisions, example Q&A
└── docker-compose.yml      # qdrant + vllm + api

task2_classifier/
├── prep/                   # stratified split, prompt formatting
├── train/                  # QLoRA SFT scripts, MLflow logging
├── eval/                   # metrics, confusion matrix, before/after QA
├── docs/                   # training report (every decision, hyperparameters)
├── Dockerfile.train
└── docker-compose.yml      # mlflow + train

task3_cpu_deploy/
├── export/                 # GGUF merge/quantize, ONNX export + int8
├── bench/                  # latency harness
├── docs/                   # optimizations, benchmarks, deployment guide
└── docker-compose.yml      # qdrant + llama.cpp + api (CPU)

services/
└── api/                    # Rust workspace: axum API, router, retrieval, clients
    ├── src/
    └── tests/

models/                     # gitignored: adapters, GGUF, ONNX
README.md
```

**Structure Decision**: One folder per task for task-specific code, docs and compose file, plus shared `data/`, `notebooks/` and `services/api` (the Rust API is common to Tasks 1 and 3 and is built once, configured by environment for GPU or CPU backends).

## Complexity Tracking

No constitution violations to justify.
