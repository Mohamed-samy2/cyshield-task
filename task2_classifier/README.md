# Task 2: Genre classifier

LoRA adapter on the chatbot's LLM that outputs a story's genre.

**Result:** on the 100 held-out test stories the adapter on `Qwen/Qwen3-4B-Instruct-2507` scores **0.68 accuracy** and 0.63 macro F1 (zero-shot: 0.11 and 0.09).

**Trained adapter:** [mohamedsamyy/qwen3-genre-adapter](https://huggingface.co/mohamedsamyy/qwen3-genre-adapter) on Hugging Face (LoRA weights, the GGUF used by the CPU deployment, and `classifier_config.json` with the prompt it needs).

**Documentation:** [docs/training.md](docs/training.md) (data, preparation, model, LoRA, training, experiments, results, confusion matrix).

## Notebooks

| Notebook | What it does |
|---|---|
| [llm-finetuning.ipynb](notebooks/llm-finetuning.ipynb) | QLoRA training of Qwen3-4B for 7 epochs on a Kaggle T4, with the outputs of the reported run |
| [chatbot-classifier.ipynb](notebooks/chatbot-classifier.ipynb) | Serves the base model and the adapter on one vLLM server with the embedder and reranker; runs the chatbot and the classifier and measures latency (Kaggle T4 x2) |
| [classifier_evaluation.ipynb](notebooks/classifier_evaluation.ipynb) | Test metrics, errors and confidence from the saved predictions; optionally runs the model again on a GPU and compares with the CPU deployment |

## Local analysis

```bash
uv sync
uv run jupyter lab notebooks/classifier_evaluation.ipynb
```

No torch or NVIDIA packages are installed locally, so section 6 of the evaluation notebook runs only on Kaggle or Colab.
