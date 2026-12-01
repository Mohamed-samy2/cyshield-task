# Task 1: Chat API

**Status:** unit tests pass, with a fake model. It has **not** been tested with a real LLM.

Run instructions are in the [project README](../README.md). Python: FastAPI, with the model and tools through LangChain (`langchain-openai` against llama.cpp).

```bash
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"query": "Summarize the story titled \"The Iron Cogwheel\""}'
```

Send the returned `session_id` with the next request to continue the conversation. Add `"stream": true` for server-sent events. The contract is in [api.openapi.yaml](../../specs/001-story-ai-system/contracts/api.openapi.yaml).

## How a turn works

1. The rules router (`api/router.py`) looks for a story ID, a known title or a genre listing, and runs that lookup itself.
2. A story ID that does not exist is refused at once.
3. The model may call tools for up to 3 rounds, then must answer.
4. On a first question, an answer given without any lookup is discarded and a search runs first.
5. Sources come from tool results; if the answer names some of them, only those are listed.

| Tool | Returns |
|---|---|
| `get_story` | Full story by ID |
| `find_story_by_title` | Full story by exact title, ignoring case |
| `list_stories_by_genre` | 10 stories per page |
| `search_stories` | Top 5 stories: matched chunks and their neighbours |

## Limits

- Sessions are held in memory: lost on restart, expire after 30 idle minutes, at most 1,000. Run one API process.
- History is capped at about 6,000 characters and tool text at 16,000 per turn, for an 8,192-token context.
- No authentication; ports are bound to localhost.

Settings are listed in [.env.example](../.env.example). Export them in the shell when running on the host.
