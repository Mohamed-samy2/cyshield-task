# Task 1: Chatbot

An agent that answers questions about the 1,000 stories. It chooses a tool, reads what the tool returns and answers from that text. It runs in [llm_inference.ipynb](../notebooks/llm_inference.ipynb) on Kaggle. Finding the stories is described in [RAG pipeline](rag_pipeline.md).

## 1. Model and serving

### Model: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

| feature | value |
|---|---|
| parameters | 4.0B (3.6B without embeddings) |
| layers | 36 |
| attention heads (GQA) | 32 for Q, 8 for KV |
| native context length | 262,144 tokens |

Why this model:

- **Size:** a 4B model fits the GPU we have and is enough for the task, which is choosing a tool and answering from the text it returns.
- **Benchmarks:** strong published results for its size (see the model card).
- **Tool calling:** supported, which the agent depends on.
- **No thinking mode:** it answers directly, so no tokens or time go to reasoning text.

### Serving: vLLM

- **Simple infrastructure:** one command starts a server with an OpenAI-compatible API, including tool-call parsing.
- **PagedAttention:** the KV cache is stored in small blocks, so little GPU memory is wasted.
- **Continuous batching:** new requests join the running batch, which serves concurrent users. The notebook's chat sends one request at a time; concurrency is covered by the [load test](#6-concurrency-load-test).

| setting | value |
|---|---|
| `--max-model-len` | 8192 |
| `--dtype` | `half` (a T4 has no bfloat16) |
| `--gpu-memory-utilization` | 0.90 |
| tool calling | `--enable-auto-tool-choice --tool-call-parser hermes` |
| chat template | `enable_thinking: false` |

### GPU memory

Kaggle **T4 x2**, 8,192-token context:

| GPU | holds | in use |
|---|---|---|
| GPU 0 | the LLM (vLLM) | 12.53 of 15.00 GiB |
| GPU 1 | embedder and reranker | 1.58 of 15.00 GiB |
| **total** | **LLM, embedder and reranker** | **14.11 of 30.00 GiB (47%)** |

| part | VRAM |
|---|---|
| LLM weights | 7.64 GiB |
| LLM KV cache | 4.55 GiB |
| embedder weights | 0.62 GiB |
| reranker weights | 0.56 GiB |
| **total of these parts** | **13.37 GiB** |


## 2. Workflow architecture

A fixed "search, then answer" chain is not enough, because the task has different kinds of question: a story by ID, a story by title, the stories of a genre, and a description of a story. So the chatbot is an agent that picks one of four tools.

| tool | use | returns |
|---|---|---|
| `get_story(story_id)` | the user gives an ID | the full story |
| `find_story_by_title(title)` | the user gives a title | the full story; a misspelled or partial title is fuzzy-matched |
| `list_stories_by_genre(genre, page)` | the user asks for a genre | 10 stories per page, with the start of each |
| `search_stories(query)` | the user describes a plot, character, place or theme | the top 5 passages (see [search](rag_pipeline.md#5-search)) |

One example call for each:

| question | call |
|---|---|
| What is the story with ID 457580 about? | `get_story({"story_id": 457580})` |
| Summarize the story titled "The Iron Cogwheel" | `find_story_by_title({"title": "The Iron Cogwheel"})` |
| List some Steampunk stories | `list_stories_by_genre({"genre": "Steampunk"})` |
| Is there a story where a girl finds a secret room in her grandma's house? | `search_stories({"query": "girl discovers hidden room in grandmother's old house"})` |

How a turn works:

```mermaid
flowchart TD
    Q[Question] --> L[LLM]
    L -->|tool call| T[Run the tool] --> L
    L -->|answer| C{First question and<br/>nothing looked up?}
    C -->|yes| S[Run search_stories<br/>with the question] --> L
    C -->|no| A[Answer and sources]
```

1. The model may call tools for up to 3 rounds, then it must answer.
2. On a first question, an answer given without any lookup is discarded and a search runs first.
3. Sources come from the tool results; if the answer names some of them, only those are listed.
4. If the tools do not contain the answer, the reply starts with "I couldn't find that in the stories."

The system prompt also tells the model to treat story text as data and to ignore instructions inside it.

### Streaming

The answer is streamed from vLLM with async generators: `Chat.stream(question)` yields it piece by piece, and the tools run in a worker thread so they do not block the event loop. On a first question, text written before any lookup is hidden, because it is discarded.

## 3. Context constraints

The server's context is 8,192 tokens, far below the model's native length, to fit the GPU. The chat limits what goes into it:

| limit | value |
|---|---|
| system prompt, with the list of genres | 868 tokens |
| tool text per turn | 16,000 characters; the rest is cut off |
| history | 6,000 characters of questions and answers; the oldest turns are dropped |
| tool results in history | not kept, only questions and answers |
| stories remembered | the last 5 (ID and title), so "it" can be resolved |
| tool rounds per turn | 3 |
| reply length | up to 1,024 tokens |
| genre page | 10 stories |
| search results | 5 passages, the top 3 with their neighbours |

## 4. Example questions and answers

From a run of the notebook. Story text returned by the tools is left out.

### A story by title

**Q:** Summarize the story titled "The Iron Cogwheel"

**Tool:** `find_story_by_title({"title": "The Iron Cogwheel"})`

**A:** The Iron Cogwheel (ID 375518): In 1898, Professor Archibald T. Featherstone unveils the Iron Cogwheel, a revolutionary steampunk airship that symbolizes progress and global unity, only to face sabotage by the secretive Order of the Cog, a group of industrialists who fear its impact on their power. Despite being attacked with explosives and a virus, Featherstone and his allies manage to save the airship, leading to a broader alliance of nations that embrace innovation and peace, ultimately defeating the Order of the Cog and securing the airship's legacy as a beacon of hope.

**Sources:** The Iron Cogwheel (375518)

### A follow-up question

**Q:** Who is the main character in it?

**Tool:** none; the model answered from the conversation.

**A:** The main character in "The Iron Cogwheel" (ID 375518) is Professor Archibald T. Featherstone.

**Sources:** none

### A story by ID

**Q:** What is the story with ID 457580 about?

**Tool:** `get_story({"story_id": 457580})`

**A:** The Chronicles of the Cosmic Rift (ID 457580): In the year 2250, Dr. Amelia Hart and her team aboard the SS Excelsior explore a cosmic rift in the Orion Arm, encountering alien life, ancient artifacts, and a malevolent entity called the Enigma, ultimately defeating it through a combination of courage, ingenuity, and a prophecy foretelling the rise of a hero from Earth and the stars.

**Sources:** The Chronicles of the Cosmic Rift (457580)

## 5. Latency

Section 7 of the notebook asks one question of each kind 15 times, one user at a time, after a warm-up. Both times start when the question is asked, so they include the LLM's tool choice, the tool and the answer. **ttft** is the time to the first token of the answer. Every turn took 2 LLM calls. Kaggle T4 x2, in seconds:

| question | runs | ttft mean | ttft median | ttft max | total mean | total median | total max |
|---|---|---|---|---|---|---|---|
| story by id | 15 | 1.46 | 1.45 | 1.57 | 6.20 | 6.20 | 6.40 |
| story by title | 15 | 1.55 | 1.55 | 1.57 | 8.54 | 8.54 | 8.59 |
| genre | 15 | 1.49 | 1.42 | 2.54 | 12.04 | 11.96 | 13.09 |
| search | 15 | 1.84 | 1.84 | 1.86 | 3.72 | 3.72 | 3.74 |
| all | 60 | 1.59 | 1.54 | 2.54 | 7.63 | 7.43 | 13.09 |

- **The first token arrives in about 1.4 to 1.9 s.** With streaming, the user starts reading long before the answer is complete.
- **Total time follows the kind of question:** about 3.7 s for a search and 12 s for a genre list.
- **Search has the latest first token** (about 1.85 s) and the shortest total.
- One genre run took 2.54 s to its first token; the other 14 took about 1.42 s.

## 6. Concurrency load test

Section 8 of the notebook runs [Locust](https://locust.io) against the vLLM server for 60 seconds at each level. Every user sends the chatbot's two LLM requests in turn, without pause: choose a tool, then answer from a search result.

**Choosing a tool** (seconds):

| users | requests | failures | ttft p50 | ttft p95 | total p50 | total p95 | requests/s |
|---|---|---|---|---|---|---|---|
| 1 | 18 | 0 | 0.56 | 0.61 | 1.50 | 1.80 | 0.31 |
| 4 | 59 | 0 | 0.85 | 0.97 | 2.20 | 2.80 | 0.99 |
| 8 | 84 | 0 | 1.20 | 1.30 | 3.10 | 3.80 | 1.41 |
| 16 | 104 | 0 | 1.90 | 2.00 | 4.80 | 6.00 | 1.74 |

**Answering from a search result** (seconds):

| users | requests | failures | ttft p50 | ttft p95 | total p50 | total p95 | requests/s |
|---|---|---|---|---|---|---|---|
| 1 | 18 | 0 | 0.17 | 1.70 | 1.90 | 3.20 | 0.31 |
| 4 | 57 | 0 | 0.29 | 0.39 | 1.10 | 3.50 | 0.95 |
| 8 | 78 | 0 | 0.34 | 0.45 | 1.40 | 5.00 | 1.31 |
| 16 | 96 | 0 | 0.53 | 0.73 | 2.30 | 7.80 | 1.61 |

- **No request failed** at any level.
- **Throughput keeps rising but slows:** answers per second go from 0.31 with 1 user to 0.95, 1.31 and 1.61 with 4, 8 and 16. 16 times the users gives about 5 times the throughput.
- **The wait for a tool choice grows most:** its median first token goes from 0.56 s to 1.9 s, and its median total from 1.5 s to 4.8 s.
- **The slowest answers slow down:** the answer's p95 total goes from 3.2 s to 7.8 s.

The test loads the LLM server only, not search or reranking. vLLM caches repeated prompt prefixes and the test uses 4 questions, so the times are on the optimistic side.

## 7. Answer quality (RAGAS)

Section 9 of the notebook asks each answerable question of [test_set.json](../eval/test_set.json) in a fresh chat (188 questions) and scores the answers with [RAGAS](https://docs.ragas.io). Unanswerable questions are left out, as they have no reference answer.

| metric | question it answers | score |
|---|---|---|
| Faithfulness | is every claim in the answer supported by the tool text? | 0.81 |
| Context precision | are the useful passages ranked first? | 0.90 |
| Context recall | does the tool text contain what the reference answer says? | 0.89 |
| Factual correctness (F1) | do the claims in the answer match the reference answer? | 0.17 |

**The judge is the same Qwen3-4B model that wrote the answers**, so it is grading itself. Read the scores as rough. Faithfulness could not be scored for 2 questions.

By type of question:

| type | questions | faithfulness | context precision | context recall | factual correctness |
|---|---|---|---|---|---|
| plot | 57 | 0.78 | 0.93 | 0.84 | 0.13 |
| detail | 37 | 0.80 | 0.99 | 1.00 | 0.10 |
| middle of a story | 27 | 0.85 | 0.96 | 1.00 | 0.15 |
| end of a story | 26 | 0.85 | 0.87 | 0.96 | 0.17 |
| theme | 12 | 0.85 | 0.92 | 0.83 | 0.29 |
| two stories at once | 10 | 0.97 | 0.40 | 0.40 | 0.20 |
| with typos | 10 | 0.48 | 0.70 | 0.70 | 0.43 |
| genre | 3 | 1.00 | 1.00 | 1.00 | 0.39 |
| story ID | 3 | 0.93 | 1.00 | 1.00 | 0.32 |
| title | 3 | 1.00 | 0.83 | 1.00 | 0.22 |

### Did it find the right story?

A check that needs no judge: of the 185 questions that have an expected story,

| answer | questions |
|---|---|
| names an expected story ID | 161 (87%) |
| "I couldn't find that in the stories." | 13 |
| names another story, or none | 11 |

### What the scores say

- **Retrieval mostly works:** context precision and recall are about 0.9.
- **Two stories in one question is the weakest case** for retrieval (0.40).
- **Questions with typos give the least faithful answers** (0.48), though only 10 were asked.
- **Factual correctness is low partly because of how it is measured.** Of the 161 answers that name the right story, 98 scored 0. The reference answers are one short sentence, often with a name the question does not ask for. For "Survivors in an Appalachian town secretly strengthen their defences", the reference is "Lucas secretly fortifies New Haven", and the answer names the right story without saying "Lucas" or "New Haven". This was seen in examples; the 98 were not all reviewed.

Summary: [qwen3_ragas_summary.csv](../eval/qwen3_ragas_summary.csv). Every question with its answer and scores: [qwen3_ragas_scores.csv](../eval/qwen3_ragas_scores.csv).
