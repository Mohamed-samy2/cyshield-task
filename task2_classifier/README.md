# Task 2: Genre classifier

LoRA adapter on the chatbot's LLM (Qwen2.5-3B-Instruct) that outputs a story's genre.

**Status:** the training notebook is written and syntax-checked. It has **not been run** yet.

## Train on Google Colab

Upload [notebooks/classifier_training.ipynb](notebooks/classifier_training.ipynb), choose a GPU runtime and run all cells. It downloads `genre_lora_results.zip`; unpack the adapter into `../models/genre-lora/` and the reports into `docs/`.

## Local analysis

```bash
uv sync
```

No torch or NVIDIA packages are installed locally.
