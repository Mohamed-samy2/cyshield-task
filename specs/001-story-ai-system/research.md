# Phase 0 Research: Decisions

Decisions marked **(user)** were negotiated and chosen by the user; others are my recommendations and open to change.

## D1. Base LLM
- **Decision (user)**: Qwen2.5-3B-Instruct class, single shared model.
- **Rationale**: Fits QLoRA on 24GB with ample headroom, and in 4-bit (~2GB) serves on the 6GB dev GPU with short context. Usable on CPU after int4 GGUF.
- **Alternatives**: 1.5B (weaker quality), 7-8B (slow on CPU, tight with training).

## D2. Single model plus adapter
- **Decision (user)**: One LLM; classification via LoRA adapter, chat runs without it.
- **Rationale**: Chat is unchanged by construction, so catastrophic forgetting cannot affect it when the adapter is off. A before/after QA review still proves the end-to-end claim (the base model, prompts and retrieval are unchanged).
- **Alternatives**: joint fine-tune with replay (riskier), two models (not preferred by the brief).
- **Risk**: Per-request adapter toggling must work on both servers (see D6).

## D3. Classifier formulation
- **Decision (user)**: Generative label output with the adapter, constrained to the 100 labels (vLLM guided decoding / llama.cpp GBNF grammar).
- **Rationale**: Works on the same served LLM in both GPU and CPU modes; guarantees a valid label. Confidence comes from label-token logprobs.
- **Alternatives**: classification head (needs separate export), hidden-state plus logistic regression.
- **Notes**: Use short label IDs or full names? Decide in the training notebook by ablation; log both in MLflow. About 10 stories per genre, so use a stratified split (for example 70/10/20 gives only about 2 test items per class). Report macro-F1 and consider cross-validation or grouped repeated splits for stability.

## D4. Training location and tracking
- **Decision (user)**: Train on a rented/cloud 24GB GPU; serve locally.
- **MLflow**: Local MLflow server in Compose. Cloud runs log to a file store, and the `mlruns` directory is downloaded and imported locally (or tunneled to the local server). Open item: pick the transfer method when we choose the cloud provider.
- **Hyperparameters to document**: rank, alpha, dropout, target modules, LR, epochs, batch size, max length, seed, quantization config.

## D5. Retrieval
- **Decision (user)**: Query router plus hybrid search plus metadata filters.
- **Router**: Rules first (regex for story ID, quoted title, known genre names), then a fallback to semantic search. Optionally let the LLM disambiguate ambiguous cases.
- **Index**: Qdrant collection with payload `{story_id, title, genre, chunk_idx}`. **(user)** Chunk on newlines; lines under 30 tokens are merged and title and genre are prefixed. Dense plus BM25 vectors, fused with RRF.
- **Genre listing**: Payload filter plus pagination, not vector search.
- **Sparse vectors**: Qdrant native BM25 (verified on 1.20.2, `task1_chatbot/docs/spike_sparse.md`).
- **Whole-story context**: Stories are short, so for ID/title/summarize queries, pass the full story text instead of chunks.

## D6. Serving
- **GPU (user)**: vLLM, 4-bit AWQ/GPTQ or bitsandbytes base; multi-LoRA for the classifier; guided decoding for labels. Turing (RTX 2060) support must be verified in a spike, and context/KV cache sized to fit 6GB.
- **CPU**: llama.cpp server with GGUF Q4_K_M base. The LoRA is converted to GGUF and applied per request using the server's per-request LoRA scale. Fallback if that is unreliable: two llama-server processes sharing the memory-mapped base file.
- **Why not SGLang**: weaker on Turing and no clear advantage here.

## D7. Embeddings and reranking
- **Decision (user)**: bge-base-en-v1.5 (768-d) via ONNX, fp32 for GPU/dev and int8-quantized for CPU. Run in-process in Rust through `ort`, with the same model in Python ingestion.
- **Parity test**: Python and Rust embeddings agree within tolerance on a fixture set.
- **Reranker**: bge-reranker-base ONNX is optional, enabled only if the QA review shows ranking errors and CPU latency allows it.
- **Memory note**: 7GB RAM on the dev host; keep Qdrant, embedding model and the LLM within that.

## D8. Rust stack
- **Decision (user)**: axum + tokio, `reqwest` to the OpenAI-compatible LLM server (SSE streaming), `ort` for embeddings, `qdrant-client`.

## D9. Docker
- **Decision (user)**: Separate compose file per task (`task1_chatbot`, `task2_classifier`, `task3_cpu_deploy`).
- **Consequence**: Qdrant and API definitions repeat between Tasks 1 and 3. Mitigate with shared Dockerfiles under `services/api` and a common `.env`.

## D10. Quality evaluation
- **Decision (user)**: Manual review only.
- **Caveat (to discuss)**: Manual review is not repeatable and cannot cleanly show a 2-point difference over 50 questions. Mitigation within the choice: a fixed question set with gold answers/source IDs written once, deterministic decoding (temperature 0), and a fixed review rubric (correct / partially / wrong / hallucinated, plus refusal correctness) scored blind to before/after. Retrieval hit@k can still be computed automatically at no review cost. SC-004 is therefore interpreted as "no more than 1 additional wrong answer per 50 questions"; we can revisit adding an automatic check later.

## D11. CPU optimization plan (Task 3)
- GGUF Q4_K_M (and compare Q5/Q8) for the LLM, int8 ONNX for embeddings, prompt budget reduction (fewer/shorter chunks), streaming, KV prompt cache for the shared system prompt, thread tuning, and measured p50/p95 latency under documented conditions. A distilled/pruned model is out of scope but discussed as a further step.

## D12. Chat design (user, 2026-12-01)
- Server-side in-memory sessions (30-minute idle expiry).
- The model has tools (`get_story`, `find_story_by_title`, `list_stories_by_genre`, `search_stories`), at most 3 rounds. A rules router runs clear ID/title/genre lookups itself; a missing ID is refused without calling the model.
- Hybrid results are grouped by story in code, because Qdrant's grouped query gave unstable hybrid rankings.
- vLLM runs locally on the 6GB RTX 2060; the API serves a chat page at `/`. No reranker yet.

## D13. Python only, one project per task (user, 2026-12-01)
- The Rust API is replaced by Python (FastAPI) with LangChain for the model and tools. This supersedes D8 and every mention of Rust.
- Each task folder is a separate project (dependencies, lock file, config, Dockerfile/compose where needed). Only `data/`, `models/` and the PDF are shared. This supersedes the root compose file and `services/api`.
- The Rust code is kept in the local git ref `refs/backup/rust-api`.

## D14. llama.cpp only (user, 2026-12-01)
- vLLM is removed. llama.cpp serves the model for all tasks, on the local GPU for Tasks 1 and 2 and on CPU for Task 3. This supersedes D6 and every other mention of vLLM.
