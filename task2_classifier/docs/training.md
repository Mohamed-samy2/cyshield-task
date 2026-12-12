# Task 2: how the genre classifier was trained

A LoRA adapter on the chatbot's own LLM, `Qwen/Qwen3-4B-Instruct-2507`, predicts a story's genre. On the 100 held-out test stories it scores **0.68 accuracy** and **0.63 macro F1**, against 0.11 and 0.09 for the same model without training.

Numbers in this document come from the files of the training run, copied into this folder. Items marked **[confirm]** are not recorded in those files.

## 1. Approach

**One model for both tasks.** The chatbot runs the base model; classification switches the adapter on. LoRA leaves the base weights untouched, so the chatbot's model is the same after training as before, and serving both tasks needs one set of weights in memory.

Alternatives considered (not benchmarked here):

| Alternative | Why not |
|---|---|
| A separate small classifier (an encoder, or embeddings with logistic regression) | Cheaper and faster to run, but a second model to train and serve |
| Full fine-tuning of the LLM | Changes the weights the chatbot uses, and needs far more memory |
| Prompting the LLM without training | Measured: 0.11 accuracy |

## 2. Data

- **Source:** `FareedKhan/1k_stories_100_genre`, revision `c13f99d8b59118f63f9f67876e9e67b90578315f`.
- **Genres:** the dataset has **99**, not 100. `Historical Adventure` has 20 stories and every other genre 10.
- **Split:** stratified by genre with seed 42 into 800 training, 100 validation and 100 test stories ([splits.csv](splits.csv)). About 8 training, 1 validation and 1 test story per genre.
- **Text:** the raw story. Stories longer than 4,096 tokens are cut at the end.
- **Format:** a system prompt, `Story:\n{story}\n\nGenre:`, and the genre name as the answer. The exact strings are saved with the adapter in `classifier_config.json`, and the CPU deployment reads them from there.

**A known loss of training data.** Each epoch used **760 of the 800** training stories (5,321 examples seen over 7 epochs). The likely cause is the trainer's sequence-length limit: a story too long for it loses the answer, and the example is dropped. **[confirm the length limit used]**

## 3. Settings

| Setting | Value | Reason |
|---|---|---|
| LoRA rank / alpha | 16 / 32 | A common middle size: enough for a 99-way choice without a large adapter |
| LoRA dropout | 0.05 | Light regularisation, as there are few examples per genre |
| Adapted layers | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | All attention and feed-forward projections |
| Trained parameters | 33.0 million | Under 1% of the model |
| Epochs | 7 | Long enough to see validation scores level off |
| Batch size / accumulation | 4 / 8 (32 effective) | Fits the GPU while keeping updates stable; 24 steps per epoch |
| Learning rate | 2e-4, cosine, 10% warm-up | Usual range for LoRA |
| Weight decay / gradient clipping | 0.01 / 1.0 | Standard safeguards |
| Seed | 42 | Reproducibility |

The full list is in [config.json](config.json). The base model was loaded in 4-bit (NF4, QLoRA) to save memory **[confirm: taken from the notebook]**.

## 4. Time and memory

| | |
|---|---|
| Training time | 418 minutes (about 7 hours) |
| Peak GPU memory | 10.1 GB, within the 24 GB budget |
| GPU | **[confirm]** |
| Adapter size | 132 MB (64 MB as a GGUF file for the CPU deployment) |

## 5. How training went

![Loss and validation scores by epoch](training_curves.png)

| Epoch | Validation accuracy | Macro F1 | Invalid answers | Validation loss |
|---|---|---|---|---|
| 1 | 0.43 | 0.379 | 25% | 0.480 |
| 2 | 0.62 | 0.551 | 1% | 0.293 |
| 3 | 0.63 | 0.561 | 2% | 0.243 |
| 4 | 0.71 | 0.668 | 4% | 0.233 |
| 5 | 0.72 | 0.682 | 3% | 0.240 |
| 6 | 0.72 | 0.675 | 4% | 0.253 |
| 7 | 0.72 | 0.678 | 4% | 0.253 |

- **Epochs 1 and 2:** the model learns the answer format (invalid answers fall from 25% to 1%) and most of the accuracy.
- **After epoch 4:** validation loss rises while training loss goes to nearly zero, with every training token predicted correctly by epoch 6. This is overfitting, expected with about 8 stories per genre.
- **Adapter kept:** the epoch with the best validation macro F1, which is epoch 5.

## 6. Test results

| | Accuracy | Macro precision | Macro recall | Macro F1 | Invalid |
|---|---|---|---|---|---|
| Base model, zero-shot | 0.11 | 0.082 | 0.111 | 0.086 | 9% |
| **With the adapter** | **0.68** | **0.608** | **0.682** | **0.630** | **3%** |
| With the adapter, genre name hidden in the story | 0.66 | 0.577 | 0.662 | 0.603 | 3% |

- **Little dependence on the genre's name:** hiding it costs 2 points.
- **Small test set:** with 100 stories the 95% interval of the accuracy is about 0.59 to 0.77.
- **Errors:** many are between near-identical labels, which the dataset keeps apart.
- **Confidence is informative:** of the 62% of stories answered with confidence 0.7 or more, 89% are right.

![Confusion matrix](confusion_matrix.png)

Per-genre scores are in [classification_report.txt](classification_report.txt). With one test story per genre, each is simply right or wrong. More analysis: [classifier_evaluation.ipynb](../notebooks/classifier_evaluation.ipynb).

## 7. Is the chatbot preserved?

Five story questions were answered with the adapter switched off, before and after training: all five answers are identical ([preservation_check.csv](preservation_check.csv)). This is expected, as LoRA does not change the base weights.

**Limit of this evidence:** it is five questions. A stronger check is to run the whole Task 1 test set on the served model before and after, which has not been done.

## 8. Challenges

| Challenge | What was done |
|---|---|
| Very few examples per genre | Stratified split; macro metrics; best epoch chosen on validation |
| Answers that are not a genre name | Fell from 25% to 3% with training. The CPU deployment restricts output to the 99 names with a grammar |
| Overfitting after epoch 4 | Adapter chosen by validation macro F1, not the last epoch |
| Limited GPU memory | 4-bit base model and gradient accumulation |
| Moving to CPU | Adapter converted to GGUF. On 30 test stories it got 25 right (the GPU run got 21), giving the same answer on 22 |

## 9. What I would do differently

- Keep long stories in training by raising the length limit or cutting the story before adding the answer.
- Stop at 5 epochs, or stop early on validation loss.
- Merge near-duplicate genres, or report a second score that treats them as one.
- Add training data for each genre.
- Compare with a small encoder classifier, which would be much faster on CPU.
