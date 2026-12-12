# Task 2: Genre classifier

LoRA adapter on the chatbot's LLM that outputs a story's genre.

**Result:** on the 100 held-out test stories the adapter on `Qwen/Qwen3-4B-Instruct-2507` scores **0.68 accuracy** and 0.63 macro F1 (zero-shot: 0.11 and 0.09).

**Training documentation:** [docs/training.md](docs/training.md) (method, settings, curves, test results, limits).

## Notebooks

| Notebook | What it does |
|---|---|
| [llm-finetuning.ipynb](notebooks/llm-finetuning.ipynb) | QLoRA training on a GPU. This copy is set to Qwen2.5-3B and 5 epochs; the adapter in `../models/adapter/` was trained on Qwen3-4B for 7 epochs (see its `config.json`) |
| [classifier_evaluation.ipynb](notebooks/classifier_evaluation.ipynb) | Test metrics, errors and confidence from the saved predictions; optionally runs the model again on a GPU and compares with the CPU deployment |

## Local analysis

```bash
uv sync
uv run jupyter lab notebooks/classifier_evaluation.ipynb
```

No torch or NVIDIA packages are installed locally, so section 6 of the evaluation notebook runs only on Kaggle or Colab.
