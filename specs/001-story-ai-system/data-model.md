# Data Model

## Story
| Field | Type | Rules |
|---|---|---|
| id | int | unique, from dataset |
| title | string | non-empty; not guaranteed unique |
| genre | string | one of 100 labels |
| story | string | full text |

## Genre
`name` (unique), `label_id` (0-99), `story_ids[]`. Built from the dataset; stored in `data/processed/labels.json`.

## Split
`story_id`, `split` in {train, val, test}. Stratified by genre, fixed seed, stored in `data/processed/splits.parquet`. Stories in the test split are still searchable by the chatbot (the chatbot is not trained on them).

## Chunk (Qdrant point)
| Field | Type |
|---|---|
| point id | uuid (derived from story_id + chunk_idx) |
| dense vector | 768 floats (bge-base) |
| sparse vector | term weights |
| payload.story_id | int (indexed) |
| payload.title | string (indexed) |
| payload.genre | string (indexed) |
| payload.chunk_idx | int |
| payload.text | string |

## ChatRequest / ChatResponse
Request: `query`, optional `top_k`, `stream`. Response: `answer`, `sources[] {story_id, title, genre, snippet}`, `route` (id/title/genre/semantic), `grounded` (bool; false when declined).

## ClassifyRequest / ClassifyResponse
Request: `text`. Response: `genre`, `confidence`, optional `top_k[] {genre, score}`.

## TrainingRun (MLflow)
Params (all hyperparameters), metrics per step/epoch (loss, val accuracy, macro-F1), artifacts (adapter, confusion matrix, report), tags (git sha, dataset hash, GPU, duration).

## QAItem (evaluation set)
`qid`, `type` {id, title, genre, theme, detail, unanswerable}, `question`, `gold_story_ids[]`, `gold_answer`, `reviews[] {phase: before|after, verdict, notes}`.

## State transition
Training run: created -> training -> evaluated -> adapter exported (GGUF/ONNX) -> deployed. Adapter is only enabled by classify requests.
