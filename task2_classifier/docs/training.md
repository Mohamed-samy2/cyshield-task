# Task 2: Genre classifier

A LoRA adapter on the chatbot's own LLM, `Qwen/Qwen3-4B-Instruct-2507`, predicts a story's genre.

## 1. Data analysis

- **Source:** `FareedKhan/1k_stories_100_genre`, revision `c13f99d8b59118f63f9f67876e9e67b90578315f`.
- **1,000 stories in 99 genres** (not 100, as the name suggests).
- **Balanced:** 10 stories per genre, except `Historical Adventure` with 20.

| story length | min | median | mean | 95th percentile | max |
|---|---|---|---|---|---|
| words | 83 | 978 | 985 | 1,669 | 3,093 |
| tokens (Qwen3-4B) | 95 | 1,202 | 1,208 | 2,011 | 3,677 |

## 2. Data preparation

The split is **stratified by genre** with seed 42, so every genre is in all three parts. With only 10 stories per genre, a plain random split could leave a genre with no training or no test story.

```python
def stratified_split(frame, val_fraction, test_fraction, seed):
    rng = random.Random(seed)
    split = {}
    for _, group in frame.groupby("genre", sort=True):
        ids = sorted(group["id"])
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * test_fraction))
        n_val = max(1, round(len(ids) * val_fraction))
        for i, story_id in enumerate(ids):
            split[story_id] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return frame["id"].map(split)
```

| part | stories | per genre | `Historical Adventure` |
|---|---|---|---|
| train | 800 | 8 | 16 |
| validation | 100 | 1 | 2 |
| test | 100 | 1 | 2 |

The split is saved in [splits.csv](splits.csv).

- **80 / 10 / 10:** training gets as many examples as possible while every genre keeps one story to choose the epoch (validation) and one to report (test). The cost is noisy per-genre scores.
- **Macro F1 to choose the model:** it counts every genre equally.

- **Input:** the raw story with no text cleaning, so the classifier takes a story as a user would give it. The limit of 4,096 tokens is above the longest story (3,677), so none is cut.
- **Format:** a system prompt ("You are a story genre classifier. Reply with the genre name only."), then `Story:\n{story}\n\nGenre:`, with the genre name as the answer. The exact strings are saved with the adapter in `classifier_config.json`, which the CPU deployment reads, so training and serving use the same prompt. The short answer is all the model has to generate, and the loss is computed on it alone.

## 3. Model

**[Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)**, the same model the [chatbot](../../task1_chatbot/docs/chatbot.md) uses, so **one model serves both tasks**. The chatbot runs the base model; classification switches the adapter on. LoRA leaves the base weights unchanged, and both tasks need only one set of weights in memory.

### Why LoRA, and not the alternatives

| method | why not |
|---|---|
| Prompting without training | measured: 0.11 accuracy |
| Full fine-tuning | changes the weights the chatbot uses, needs far more GPU memory, and 800 stories are too few to train 4 billion parameters safely |
| A separate small classifier (encoder, or embeddings with logistic regression) | a second model to train and serve. It was not tried, so its accuracy here is unknown |
| A classification head on the LLM | tried on Qwen2.5-3B: 0.66, against 0.73 when the same model writes the genre name |
| **LoRA that writes the genre name** (chosen) | base weights stay frozen, the adapter is small and can be switched on per request |

The price of writing the name is that the model can write something that is not a genre.

### Models tried

| trial | approach | test accuracy |
|---|---|---|
| Qwen2.5-3B | LoRA, generates the genre name | **0.73** |
| Qwen2.5-3B | LoRA with a classification head | 0.66 |
| Qwen3.5-4B | LoRA | 0.71 |
| **Qwen3-4B-Instruct-2507** (chosen) | LoRA, generates the genre name | 0.68 |
| LiquidAI/LFM-1.7 | LoRA | 0.57 |

Qwen3-4B was chosen although Qwen2.5-3B and Qwen3.5-4B scored higher: it is the chatbot's model, so one set of weights serves both tasks. The cost is up to 5 points of accuracy. On 100 stories that is within the uncertainty of the measurement (about 9 points either way), so these trials do not clearly rank the top three.

The sections below describe the chosen model only.

## 4. LoRA

The base model is loaded in 4-bit (NF4, QLoRA), which leaves room on one 16 GB T4 for training. Only the small LoRA matrices are trained.

The values below are common starting values. **No hyperparameter search was run**, because one training run takes about 7 hours.

| setting | value | meaning | why |
|---|---|---|---|
| `lora_r` | 16 | width of the A and B matrices | a middle size: room to separate 99 genres without a large adapter |
| `lora_alpha` | 32 | scaling factor | twice the rank, a usual choice that strengthens the adapter's update |
| `lora_dropout` | 0.05 | dropout on the adapter's input | light regularisation, as there are few examples per genre |
| adapted layers | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | attention and feed-forward projections of every layer | genre depends on both what the model attends to and how it combines it |
| trained parameters | 33,030,144 | 0.81% of the model | |


## 5. Training

| setting | value | why |
|---|---|---|
| epochs | 7 (24 steps each) | enough to see the validation scores level off; the best epoch is kept |
| batch size x gradient accumulation | 4 x 8 (32 effective) | a small batch fits the GPU, accumulation keeps the updates stable |
| learning rate | 2e-4 | the usual range for LoRA |
| schedule | cosine, 10% warm-up | starts gently and slows down at the end |
| weight decay / gradient clipping | 0.01 / 1.0 | standard safeguards against large weights and unstable steps |
| maximum example length | 2,048 tokens | raised from TRL's default of 1,024, which cuts off the genre; still too low (see below) |
| precision | float16 | the T4 has no bfloat16 |
| optimiser | AdamW | the usual choice for transformers |
| seed | 42 | repeatable split and training |

| result | value |
|---|---|
| GPU | Tesla T4 (Kaggle) |
| **training time** | **418.3 minutes (about 7 hours)** |
| **peak GPU memory** | **10.1 GB** |
| adapter size | 132 MB (64 MB as GGUF for the CPU deployment) |

![Loss and validation scores by epoch](training_curves.png)

**A known loss of training data.** Each epoch used **760 of the 800** training stories. The notebook limits a training example to 2,048 tokens (`max_length`), and about 40 training stories are longer than that with the prompt. They lose the answer and are dropped.

## 6. Experiments

The full run, with its outputs, is in [llm-finetuning.ipynb](../notebooks/llm-finetuning.ipynb). It is tracked in [Weights & Biases](https://forge.coreweave.com/wandb/mohmedsamy-ain-shams-university/Cyshield-Task/workspace?nw=nwusermohmedsamy) (access to the workspace is needed).

### Validation during training

![W&B validation metrics](wandb_validation.png)

| epoch | step | accuracy | macro F1 | invalid answers | validation loss |
|---|---|---|---|---|---|
| 1 | 24 | 0.43 | 0.379 | 25% | 0.480 |
| 2 | 48 | 0.62 | 0.551 | 1% | 0.293 |
| 3 | 72 | 0.63 | 0.561 | 2% | 0.243 |
| 4 | 96 | 0.71 | 0.668 | 4% | 0.233 |
| **5** | **120** | **0.72** | **0.682** | **3%** | 0.240 |
| 6 | 144 | 0.72 | 0.675 | 4% | 0.253 |
| 7 | 168 | 0.72 | 0.678 | 4% | 0.253 |

- **Epochs 1 and 2:** the model learns the answer format (invalid answers fall from 25% to 1%) and most of the accuracy.
- **After epoch 4:** validation loss rises while training loss goes to nearly zero. This is overfitting, expected with about 8 stories per genre.
- **Adapter kept:** epoch 5, the best validation macro F1.

### Model comparison on the test set

![W&B test comparison](wandb_test_comparison.png)

| model | accuracy | macro precision | macro recall | macro F1 |
|---|---|---|---|---|
| zero-shot | 0.11 | 0.0816 | 0.1111 | 0.0858 |
| **LoRA** | **0.68** | **0.6077** | **0.6818** | **0.6296** |
| LoRA, genre name hidden in the story | 0.66 | 0.5774 | 0.6616 | 0.6027 |

## 7. Test results

- **LoRA raises accuracy from 0.11 to 0.68** and lowers invalid answers from 9% to 3%.
- **Little dependence on the genre's name:** hiding it in the story costs 2 points.
- **Small test set:** with 100 stories the 95% interval of the accuracy is about 0.59 to 0.77.
- **Confidence is informative:** of the 62% of stories answered with confidence 0.7 or more, 89% are right.

Per-genre scores are in [classification_report.txt](classification_report.txt). With one test story for almost every genre, a genre is simply right or wrong. More analysis: [classifier_evaluation.ipynb](../notebooks/classifier_evaluation.ipynb).

## 8. Confusion matrix

![Confusion matrix](confusion_matrix.png)

The most frequent confusions, each seen once:

| true genre | predicted |
|---|---|
| Alternate Reality | Futuristic |
| Animal Fiction | Sports |
| Detective Fiction | Crime |
| Espionage | Spy Fiction |
| Experimental | Historical Fiction |
| Fairy Tale | Fantasy |
| Fantasy | Magical Realism |
| Hard Science Fiction | Techno-Thriller |
| Horror | Psychological Horror |
| Humor | Comedy |
| Mystery Thriller | Mystery |
| Noir | Thriller |
| Philosophical Comedy | Humor |
| Psychological Horror | Supernatural Comedy |
| Psychological Thriller | Experimental |
| Religious Fiction | Mythic Fiction |
| Romantic Fantasy | Steampunk Fantasy |
| Satire | Humor |
| Science Fiction | Space Opera |
| Slice of Life | Anthology |

No pair repeats. Many are between genres that are close in meaning, such as Espionage and Spy Fiction, or Humor and Comedy.

## 9. Is the chatbot preserved?

Five story questions were answered with the adapter switched off, before and after training: all five answers are identical ([preservation_check.csv](preservation_check.csv)). This is expected, as LoRA does not change the base weights.

**Limit of this evidence:** it is five questions. A stronger check is to run the whole Task 1 test set on the served model before and after, which has not been done.

## 10. Challenges

| Challenge | What was done |
|---|---|
| Very few examples per genre | Stratified split; macro metrics; best epoch chosen on validation |
| Answers that are not a genre name | Fell from 25% to 3% with training.  |
| Overfitting after epoch 4 | Adapter chosen by validation macro F1, not the last epoch |
| Limited GPU memory | 4-bit base model and gradient accumulation |


## 11. Serving with the chatbot

[chatbot-classifier.ipynb](../notebooks/chatbot-classifier.ipynb) loads the base model once in vLLM and serves it under two names: the base model for the chatbot, and `genre` (with the adapter) for the classifier. The embedder and reranker run beside it for the chatbot's search.

### Latency

Kaggle T4 x2, one request at a time, in seconds. **ttft** is the time to the first token.

| request | runs | ttft mean | ttft median | ttft p95 | total mean | total median | total p95 |
|---|---|---|---|---|---|---|---|
| base model, genre prompt | 30 | 1.27 | 1.17 | 2.62 | 1.36 | 1.25 | 2.71 |
| **classifier (adapter)** | 30 | 1.86 | 1.77 | 3.69 | 2.04 | 1.96 | 3.92 |
| chatbot: story by id | 5 | 2.12 | 1.42 | 4.24 | 6.86 | 6.15 | 8.98 |
| chatbot: story by title | 5 | 2.33 | 1.51 | 4.82 | 9.31 | 8.48 | 11.80 |
| chatbot: genre | 5 | 1.42 | 1.31 | 1.77 | 6.65 | 6.53 | 7.00 |
| chatbot: search | 5 | 1.80 | 1.80 | 1.81 | 3.67 | 3.67 | 3.67 |

- **The adapter adds about 0.6 s** to the time to first token: 1.86 s against 1.27 s for the base model on the same 30 stories.
- **A story is classified in about 2 s.**
- With 5 runs per chatbot question, the p95 is close to the slowest run.

Every run is in [latency_runs.csv](../eval/latency_runs.csv), the summary in [latency_summary.csv](../eval/latency_summary.csv).

### Accuracy when served

The served adapter was run on the same 100 test stories ([served_predictions.csv](../eval/served_predictions.csv)):

| | accuracy | macro F1 | invalid answers |
|---|---|---|---|
| training run (4-bit base) | 0.68 | 0.630 | 3% |
| served by vLLM (fp16 base) | 0.64 | 0.602 | 7% |

The adapter was trained on a 4-bit base and served on an fp16 one, which is the likely cause of the drop. It has not been tested separately. Restricting the output to the 99 genre names would remove the invalid answers.

## 12. GPU resources

| | training | serving (chatbot and classifier) |
|---|---|---|
| GPU | Tesla T4 | 2 x Tesla T4 |
| GPU memory | 10.1 GB peak | 15.61 of 30.00 GiB (52%) |
| time | 418.3 minutes | |

Memory while serving:

| GPU | holds | in use |
|---|---|---|
| GPU 0 | LLM and adapter (vLLM) | 12.81 of 15.00 GiB |
| GPU 1 | embedder and reranker | 2.80 of 15.00 GiB |

| part | VRAM |
|---|---|
| LLM weights | 7.70 GiB |
| LLM KV cache | 4.36 GiB |
| embedder weights | 0.62 GiB |
| reranker weights | 0.56 GiB |

The adapter file is 132 MB, so serving both tasks costs far less memory than two models would.

## 13. What I would do differently

- **Keep all training stories.** Raise `max_length` above the longest story plus the prompt, so the roughly 40 dropped stories are used.
- **Stop earlier.** Validation loss was lowest at epoch 4. Early stopping at 5 epochs would have saved about 2 hours.
- **Restrict the output to the 99 names** in the GPU serving too, as the CPU deployment does, to remove invalid answers.
- **Evaluate in the precision used for serving**, or serve on a 4-bit base, to close the gap between 0.68 and 0.64.
- **Handle close genres.** Merge near-duplicates such as Espionage and Spy Fiction, or also report top-3 accuracy.
- **Get more stories per genre.** Eight training examples is the main limit.
- **Compare with a small encoder classifier**, and repeat the model trials over several splits, as 100 test stories cannot separate close results.

## 14. Results

A LoRA adapter on the chatbot's own LLM, `Qwen/Qwen3-4B-Instruct-2507`, predicts a story's genre.

| | accuracy | macro F1 |
|---|---|---|
| validation (100 stories) | **0.72** | 0.682 |
| test (100 stories) | **0.68** | 0.630 |
| test, served by vLLM | 0.64 | 0.602 |
| same model without training, test | 0.11 | 0.086 |

Served with the chatbot, a story is classified in about 2 s, and both tasks use 15.61 of 30.00 GiB of GPU memory.
