# Story Dataset AI System

Solution to [Nlp_Task.pdf](Nlp_Task.pdf): a chatbot over 1,000 stories (task 1), a genre classifier on the same model (task 2), and a CPU deployment of both (task 3). Dataset: [FareedKhan/1k_stories_100_genre](https://huggingface.co/datasets/FareedKhan/1k_stories_100_genre), used unchanged.

Each task is a separate project with its own dependencies, configuration and setup instructions.

| Folder | Task | Start here |
|---|---|---|
| [task1_chatbot/](task1_chatbot/README.md) | Story retrieval chatbot | [docs/chatbot.md](task1_chatbot/docs/chatbot.md) |
| [task2_classifier/](task2_classifier/README.md) | Genre classifier | [docs/training.md](task2_classifier/docs/training.md) |
| [task3_cpu_deploy/](task3_cpu_deploy/README.md) | CPU deployment | [README.md](task3_cpu_deploy/README.md) |

Shared: `data/` (dataset, vector database), `models/` (model files, not in git), `research/` (the LoRA, QLoRA and AdaLoRA papers behind the training choice) and `specs/` (the initial plan, written before the work started: it assumed a Rust API, ONNX embeddings, MLflow and Qwen2.5-3B, so **the task READMEs and documents are the authoritative description** of what was built).

## The design in one picture

```
                      one LLM: Qwen3-4B-Instruct-2507
                     ┌───────────────┴───────────────┐
  chat (adapter off) │                               │ classify (genre LoRA on)
                     ▼                               ▼
   question ──▶ tools: search / title / ID / genre   story ──▶ one of 99 genres
                     │
        hybrid dense + BM25 search in Qdrant ──▶ reranker ──▶ story text
```

- **One model serves both tasks.** A LoRA adapter, switched on only for classification, adds the genre task. The base weights are never changed, so the chatbot cannot be degraded (task 2, section 9).
- **The chatbot is a tool-calling agent**, not a plain retrieve-then-answer pipeline. This lets it handle a title, a story ID, a genre, or a vague description with the tool that fits (task 1, section 2).
- **Retrieval** is hybrid (dense and BM25), reranked, over chunks with chapter headings, after repeated paragraphs are removed.

## Results

| | Result | Where |
|---|---|---|
| Retrieval, right story first (194 questions) | hit@1 0.94 (with reranker) | [task 1](task1_chatbot/docs/rag_pipeline.md) |
| Answer quality, RAGAS (188 questions, GPU) | faithfulness 0.81, context precision 0.90, context recall 0.89 | [task 1, section 7](task1_chatbot/docs/chatbot.md) |
| Classification, 99 genres, 100 test stories | accuracy 0.68, macro F1 0.63 (zero-shot 0.11) | [task 2](task2_classifier/docs/training.md) |
| GPU memory, chatbot and classifier together | 15.6 GiB of the 24 GB budget | [task 2, section 12](task2_classifier/docs/training.md) |
| CPU classification accuracy | 0.70 | [task 3](task3_cpu_deploy/README.md) |
| CPU chat answers, RAGAS (20 questions) | faithfulness 0.69, context precision 0.54, recall 0.53; 7 of 20 answered "not found" | [task 3](task3_cpu_deploy/README.md#chat-answers-ragas-20-questions) |
| CPU latency, 6 cores, one user | classification about 43 s, chat first token 24 to 42 s depending on the questions | [task 3](task3_cpu_deploy/README.md) |

The CPU deployment is correct but slow: reading the prompt dominates, and a laptop CPU reads 20 to 45 tokens/s. Task 3 explains where the time goes and what would make it faster.

## Choices and assumptions

- **Model: Qwen3-4B-Instruct-2507.** It is small enough to share 24 GB with the embedder and reranker, supports tool calling, and has a base-model GGUF for CPU. Qwen2.5-3B scored higher on the GPU classification trial (0.73 against 0.68), but it lost 9 points on CPU, so Qwen3 was kept. The two are compared in [task 3](task3_cpu_deploy/README.md#comparison-with-qwen25-3b).
- **VRAM:** the 24 GB limit is read as the total for serving both tasks together. Training is a separate, earlier step (10.1 GB peak on a T4), so it is reported but not added to the serving figure.
- **Genres:** the dataset's name suggests 100 genres; the data has 99. The classifier uses the 99 found.
- **Splits:** 800 train, 100 validation and 100 test stories, stratified by genre, seed 42. Most genres have 10 stories, so each has one validation and one test story. With 100 test stories, the 95% interval of an accuracy is about 9 points either way, so small differences between models are not significant.
- **Same prompt in training and serving:** the classifier's prompt is saved with the adapter, so the CPU deployment reads the same one.
- **GPU work ran on Kaggle (T4).** The notebooks hold the outputs of the reported runs. CPU work ran on one laptop (i7-10750H, 6 cores, 10 GB RAM under WSL2).
- **Known weakness:** the CPU chatbot answers worse than the GPU one, and on some questions it fails to stop and runs on (task 3, not yet explained). It was scored on 20 questions only, as a full run would take about 20 hours. Task 2's check that the chatbot is preserved is five questions with identical answers, which is expected for a LoRA that is switched off.

## Running it

Each README has its own steps. In short:

| To | Do |
|---|---|
| Read the analysis | open the three documents above |
| Re-run retrieval evaluation | `task1_chatbot/` (`uv sync`, then the scripts in `eval/`) |
| Re-run training or the GPU chatbot | the notebooks in `task1_chatbot/notebooks/` and `task2_classifier/notebooks/` on Kaggle |
| Run the CPU system | `cd task3_cpu_deploy && cp .env.example .env`, then follow its README (Docker Compose) |
