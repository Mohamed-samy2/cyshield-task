# Task 1: Chat behavior

The chat runs in [llm_inference.ipynb](../notebooks/llm_inference.ipynb). There is no HTTP chat API or web page; the only server is vLLM's OpenAI-compatible API.

**Status:** run on Kaggle; see [chatbot](chatbot.md) for examples and timings.

## How a turn works

1. The model may call tools for up to 3 rounds, then must answer.
2. On a first question, an answer given without any lookup is discarded and a search runs first.
3. Sources come from tool results; if the answer names some of them, only those are listed.

| Tool | Returns |
|---|---|
| `get_story` | Full story by ID |
| `find_story_by_title` | Full story by exact title, ignoring case |
| `list_stories_by_genre` | 10 stories per page |
| `search_stories` | Top 5 chunks from hybrid search |

## Limits

- A conversation lives in a `Chat` object and is lost when the runtime stops.
- History is capped at about 6,000 characters and tool text at 16,000 per turn, for an 8,192-token context.
