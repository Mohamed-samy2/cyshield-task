---

description: "Task list for Story Dataset AI System"
---

# Tasks: Story Dataset AI System

> **Superseded in part (2026-12-01, research.md D13):** the API is Python (FastAPI + LangChain), not Rust, and each task folder is its own project. Rust tasks and root-level paths below are out of date.

**Input**: Design documents from `/specs/001-story-ai-system/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/api.openapi.yaml, quickstart.md

**Tests**: Only the checks the plan calls for are included (embedding/sparse parity, API contract, metric sanity). Full TDD suites were not requested.

**Organization**: Grouped by user story (US1 chatbot P1, US2 classifier P2, US4 reproducibility/docs P2, US3 CPU P3). Execution order: US1 → US2 → US4 → US3 (US4 docs are written continuously and finalized after US2).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: US1–US4, mapped to spec.md
- Constrained fields cite `data-model.md` as `Entity.field`

## Path Conventions

Paths follow plan.md: `data/`, `notebooks/`, `task1_chatbot/`, `task2_classifier/`, `task3_cpu_deploy/`, `services/api/`, `models/`.

---

## Phase 1: Setup (Shared Infrastructure)

- [x] T001 Create the repository layout from plan.md (all folders under `data/`, `notebooks/`, `task1_chatbot/`, `task2_classifier/`, `task3_cpu_deploy/`, `services/api/`, `models/`) with `.gitkeep` files
- [x] T002 Update `.gitignore` to exclude `models/`, `data/raw/`, `data/qdrant/`, `data/mlflow/`, `target/`, `.venv/`
- [x] T003 [P] Create Python project with `uv` in `pyproject.toml` (pinned deps from plan.md: datasets, transformers, peft, trl, bitsandbytes, mlflow, scikit-learn, onnxruntime, optimum, qdrant-client, pytest, ruff)
- [x] T004 [P] Initialize Rust workspace in `services/api/Cargo.toml` (axum, tokio, reqwest, ort, tokenizers, qdrant-client, serde, tracing) with `rustfmt`/`clippy` config
- [x] T005 [P] Create shared `.env.example` at repo root (ports, model paths, Qdrant URL, LLM base URL, backend mode `gpu|cpu`)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Dataset, labels, splits, and the three feasibility spikes. No story work starts before this is done.

**CRITICAL**: Spike outcomes can change D5/D6 in research.md; record results there.

- [x] T006 Download `FareedKhan/1k_stories_100_genre` into `data/raw/` with a script `task1_chatbot/ingest/download_dataset.py`; record dataset revision hash in `data/raw/REVISION.txt`
- [ ] T007 Build label map and validation in `task2_classifier/prep/build_labels.py` writing `data/processed/labels.json`; enforce `data-model.md` `Story.id` uniqueness, `Story.genre` membership in the 100 labels, and `Genre.label_id` range 0-99
- [ ] T008 Create the stratified train/val/test split in `task2_classifier/prep/make_splits.py` writing `data/processed/splits.parquet` with a fixed seed; cite `data-model.md` `Split.split` (train/val/test) and log story counts per class
- [x] T009 [P] Notebook `notebooks/00_data_exploration.ipynb`: story lengths in tokens, genre balance, near-duplicate genres, title duplicates (informs chunk size and edge cases)
- [ ] T010 [P] Spike A: run vLLM with Qwen2.5-3B-Instruct 4-bit on the RTX 2060 (6GB) in `task1_chatbot/docs/spike_vllm.md`; record whether it loads, max context, and multi-LoRA/guided decoding support; fallback decision if Turing is unsupported (e.g. llama.cpp CUDA for dev)
- [ ] T011 [P] Spike B: in `task3_cpu_deploy/docs/spike_llamacpp_lora.md` verify llama.cpp server applies a GGUF LoRA per request (scale 0 vs 1) on a toy adapter; document fallback of two processes sharing the mmap'd base
- [x] T012 [P] Spike C: in `task1_chatbot/docs/spike_sparse.md` verify whether the pinned Qdrant version supports BM25 sparse search natively; otherwise specify the hashed-TF encoder to implement in Python and Rust
- [ ] T013 Update decisions D5/D6 in `specs/001-story-ai-system/research.md` with the spike results

**Checkpoint**: Data ready, serving approach confirmed.

---

## Phase 3: User Story 1 - Ask questions about any story (Priority: P1) MVP

**Goal**: Grounded chatbot over all 1,000 stories via the Rust API.

**Independent Test**: The Task 1 scenarios in `quickstart.md` return grounded answers with citations; unanswerable questions are declined.

### Implementation for User Story 1

- [x] T014 [P] [US1] Export bge-base-en-v1.5 to ONNX (fp32) in `task1_chatbot/ingest/export_embedder.py` writing `models/bge-base/`
- [x] T015 [US1] Implement chunking in `task1_chatbot/ingest/chunk.py` (about 256 tokens with overlap, payload per `data-model.md` Chunk fields: story_id, title, genre, chunk_idx, text) plus one whole-story record for short stories
- [x] T016 [US1] Implement ingestion in `task1_chatbot/ingest/ingest.py`: dense embeddings (ONNX) + sparse vectors into a Qdrant collection with indexed payload fields `story_id`, `title`, `genre`; expect 1,000 distinct `story_id` values
- [ ] T017 [P] [US1] Write `task1_chatbot/docker-compose.yml` with `qdrant` (volume `data/qdrant`) and `vllm` (base model, GPU, short max-model-len for 6GB) services, plus `api`
- [x] T018 [P] [US1] Rust: app config and error types in `services/api/src/config.rs` and `services/api/src/error.rs`
- [x] T019 [P] [US1] Rust: ONNX embedder with `ort` + `tokenizers` in `services/api/src/embed.rs`
- [x] T020 [P] [US1] Rust: build native Qdrant BM25 query inputs (model `qdrant/bm25`, see `task1_chatbot/docs/spike_sparse.md`) in `services/api/src/sparse.rs`
- [x] T021 [US1] Parity check: `services/api/tests/embed_parity.rs` compares Rust embeddings to a Python-generated fixture in `data/processed/parity_fixture.json`
- [x] T022 [US1] Rust: Qdrant retrieval in `services/api/src/retrieve.rs` (ID filter, title filter, genre filter with pagination, hybrid dense+sparse with RRF)
- [x] T023 [US1] Rust: query router in `services/api/src/router.rs` (regex for story ID, quoted/known titles, known genre names using `Genre.name` from `data/processed/labels.json`; fallback to semantic) and unit tests for the example queries in the task PDF
- [x] T024 [US1] Rust: LLM client for the OpenAI-compatible server with streaming in `services/api/src/llm.rs`
- [x] T025 [US1] Rust: grounded prompt builder and refusal logic in `services/api/src/chat.rs` (answer only from evidence, include sources, set `grounded=false` when nothing relevant)
- [x] T026 [US1] Rust: `POST /chat` and `GET /health` handlers in `services/api/src/main.rs` matching `contracts/api.openapi.yaml`
- [ ] T027 [US1] Contract test `services/api/tests/chat_contract.rs` validating `/chat` request/response shapes and `route` enum against the OpenAPI file
- [ ] T028 [US1] Write `services/api/Dockerfile` (multi-stage) and wire it into `task1_chatbot/docker-compose.yml`
- [ ] T029 [US1] Author the manual QA set in `task1_chatbot/eval/qa_set.jsonl` (50+ items per `data-model.md` QAItem: id/title/genre/theme/detail/unanswerable) and review rubric `task1_chatbot/eval/RUBRIC.md`
- [ ] T030 [US1] Script `task1_chatbot/eval/run_eval.py` running the QA set at temperature 0, computing retrieval hit@k automatically and writing a blind review sheet `task1_chatbot/eval/review_before.csv`
- [ ] T031 [US1] Notebook `notebooks/01_chatbot_retrieval.ipynb` demonstrating each query type and recording example Q&A into `task1_chatbot/docs/example_queries.md`
- [ ] T032 [US1] Manually review `review_before.csv` and record verdict counts in `task1_chatbot/docs/qa_baseline.md`

**Checkpoint**: Chatbot works end to end on GPU/dev; baseline quality recorded (needed for US2).

---

## Phase 4: User Story 2 - Classify a story's genre (Priority: P2)

**Goal**: LoRA adapter on the same LLM that classifies into 100 genres; chat unaffected.

**Independent Test**: `/classify` returns a valid genre and confidence; held-out metrics produced; chat review after training matches baseline within tolerance.

### Implementation for User Story 2

- [ ] T033 [P] [US2] Prompt/label formatting in `task2_classifier/prep/format_sft.py` producing `data/processed/sft_{train,val,test}.jsonl` from `Story.genre` and `Split.split`; support both label-name and short-ID variants
- [ ] T034 [P] [US2] Training image `task2_classifier/Dockerfile.train` and `task2_classifier/docker-compose.yml` (mlflow service with store in `data/mlflow`, plus train service)
- [ ] T035 [US2] QLoRA SFT script `task2_classifier/train/train_lora.py` with all hyperparameters as CLI/config, MLflow logging of params, per-epoch loss/val accuracy/macro-F1, GPU peak memory, duration and hardware tags
- [ ] T036 [US2] Zero-shot baseline of the base model on the validation set in `task2_classifier/eval/zero_shot_baseline.py` logged to MLflow
- [ ] T037 [US2] Run training on the rented 24GB GPU (default config), then a small hyperparameter sweep (rank, LR, label format, epochs) logged to MLflow; record runs in `task2_classifier/docs/runs.md`
- [ ] T038 [US2] Transfer the cloud `mlruns` to local `data/mlflow` and confirm they are visible in the local MLflow UI; document the method in `task2_classifier/docs/mlflow_transfer.md`
- [ ] T039 [US2] Evaluation script `task2_classifier/eval/evaluate.py`: accuracy, per-class precision/recall/F1, macro-F1, confusion matrix image, constrained-decoding confidence from label logprobs; cite `data-model.md` `ClassifyResponse.confidence` (0-1); unit test for metric correctness on a tiny fixture
- [ ] T040 [US2] Metric evolution plots (per epoch) and error analysis of confused genre pairs in `notebooks/02_classifier_training.ipynb`
- [ ] T041 [US2] Add vLLM multi-LoRA config and guided-decoding label constraint to `task1_chatbot/docker-compose.yml`
- [ ] T042 [US2] Rust: classify path in `services/api/src/classify.rs` and `POST /classify` handler (adapter on, labels constrained, empty/oversized text returns 400) per `contracts/api.openapi.yaml`
- [ ] T043 [US2] Contract test `services/api/tests/classify_contract.rs` for `/classify`
- [ ] T044 [US2] Re-run `task1_chatbot/eval/run_eval.py` with the adapter loaded (chat requests still adapter-off), review blind into `task1_chatbot/eval/review_after.csv`, and write the before/after comparison in `task2_classifier/docs/forgetting_check.md` (verdict counts and tolerance from research.md D10)
- [ ] T045 [US2] Record peak combined GPU memory of chat + classify serving and training, and confirm <= 24GB in `task2_classifier/docs/vram_budget.md`

**Checkpoint**: Classifier trained, evaluated, served; preservation evidence recorded.

---

## Phase 5: User Story 4 - Reproduce and understand the work (Priority: P2)

**Goal**: Anyone can follow the docs to reproduce results.

**Independent Test**: A fresh reader follows the README and reproduces key results.

- [ ] T046 [P] [US4] Task 1 documentation `task1_chatbot/docs/README.md`: architecture, retrieval strategy, model choice and trade-offs, memory efficiency, alternatives considered
- [ ] T047 [P] [US4] Task 2 training report `task2_classifier/docs/README.md`: preprocessing decisions, method and justification, every hyperparameter with rationale, duration/compute, metrics at stages, challenges, what to do differently
- [ ] T048 [P] [US4] Architecture diagram (data flow and component interfaces) in `docs/architecture.md` (Mermaid) including GPU and CPU modes
- [ ] T049 [US4] Root `README.md`: setup, per-task compose commands, folder map, assumptions list, links to per-task docs
- [ ] T050 [US4] Verify a clean-clone run of Task 1 and Task 2 compose files following only the README; fix gaps found

---

## Phase 6: User Story 3 - Fast responses on CPU only (Priority: P3)

**Goal**: Chat and classification on CPU with measured low latency.

**Independent Test**: Start `task3_cpu_deploy` compose on a host without GPU, run quickstart Task 3, get p50/p95 tables.

- [ ] T051 [P] [US3] Merge adapter, convert to GGUF and quantize (Q4_K_M, plus Q5/Q8 for comparison) in `task3_cpu_deploy/export/make_gguf.sh`; convert the LoRA to GGUF in `task3_cpu_deploy/export/lora_to_gguf.sh`
- [ ] T052 [P] [US3] Quantize bge-base ONNX to int8 in `task3_cpu_deploy/export/quantize_onnx.py` and re-run the parity check (T021) with tolerance for int8
- [ ] T053 [US3] Write `task3_cpu_deploy/docker-compose.yml`: `qdrant`, `llama-server` (GGUF + LoRA, thread config), `api` with backend mode `cpu`
- [ ] T054 [US3] Rust: backend switch (gpu/cpu) and llama.cpp LoRA-per-request/GBNF grammar handling in `services/api/src/llm.rs` and `services/api/src/classify.rs`
- [ ] T055 [US3] Prompt-cost reductions for CPU (fewer/shorter chunks, shared-prefix prompt cache) in `services/api/src/chat.rs`, controlled by env flags
- [ ] T056 [US3] Latency harness `task3_cpu_deploy/bench/bench.py` measuring time-to-first-token, total time and classification time (p50/p95, warm and cold, fixed thread count, documented prompts), with CPU/RAM sampling
- [ ] T057 [US3] Run benchmarks across quantization levels and optimization toggles; store results in `task3_cpu_deploy/docs/benchmarks.md` and `notebooks/03_cpu_benchmarks.ipynb`
- [ ] T058 [US3] Accuracy-vs-speed analysis: re-run classifier test metrics and the manual QA review on the chosen quantized setup; record in `task3_cpu_deploy/docs/tradeoffs.md`
- [ ] T059 [US3] Deployment guide and further-optimization discussion (limits, stricter latency options) in `task3_cpu_deploy/docs/README.md`, including CPU/memory requirements and scalability/reliability notes

---

## Phase 7: Polish & Cross-Cutting Concerns

- [ ] T060 [P] Map every requirement of `Nlp_Task.pdf` to a doc section or artifact in `docs/requirements_traceability.md` (SC-008)
- [ ] T061 [P] Run `ruff`, `cargo fmt`, `cargo clippy` and fix findings
- [ ] T062 Final end-to-end run of `quickstart.md` for all three tasks and record outcomes
- [ ] T063 [P] Add structured logging and request timing to the API in `services/api/src/main.rs`

---

## Dependencies & Execution Order

- Phase 1 → Phase 2 → US1 → US2 → US4 → US3 → Polish.
- Phase 2 spikes (T010–T012) are independent; T013 waits for all three.
- US1 depends on T006–T008 and T013. US2 depends on US1 (baseline T032 and API foundation). US3 depends on the trained adapter (T037) and the US1/US2 API. US4 docs can begin after US1 and finish after US2.
- Within US1: T014 → T015 → T016; T018–T020 parallel; T021 needs T019/T020; T022–T026 sequential in the Rust crate; T029 can run in parallel with Rust work.

## Parallel Examples

- Phase 1: T003, T004, T005 together.
- Phase 2: T009, T010, T011, T012 together.
- US1: T014, T017, T018, T019, T020 together; T029 alongside the Rust tasks.
- US2: T033, T034 together.
- US4: T046, T047, T048 together.
- US3: T051, T052 together.

## Implementation Strategy

- **MVP**: Phases 1–3 (setup, foundation, US1) deliver a working grounded chatbot with a baseline quality record.
- **Increment 2**: US2 adds the classifier and the forgetting evidence; US4 docs follow.
- **Increment 3**: US3 adds CPU deployment and benchmarks.
- Keep documenting as you go (decisions, hyperparameters, challenges) to avoid reconstructing it at the end.
