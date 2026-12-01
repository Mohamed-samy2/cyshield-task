"""HTTP routes. See `specs/001-story-ai-system/contracts/api.openapi.yaml`.

Run:  uvicorn chatbot.api.app:create_app --factory
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

from chatbot import config
from chatbot.api.chat import run_turn
from chatbot.api.router import Router
from chatbot.api.sessions import Sessions, Turn
from chatbot.api.tools import build_tools
from chatbot.embedder import Embedder
from chatbot.search import Store

log = logging.getLogger("chatbot")
MAX_QUERY_CHARS = 2_000
UNAVAILABLE = "The language model or the story database is unavailable."
PAGE = Path(__file__).parent / "static" / "index.html"


@dataclass
class Services:
    llm: BaseChatModel
    tools: list[BaseTool]
    router: Router
    sessions: Sessions
    health: object  # async () -> (llm ok, qdrant ok)


def load_services() -> Services:
    store = Store(Embedder())
    catalog = store.catalog()
    if not catalog:
        raise RuntimeError("the collection is empty: run python -m chatbot.ingest.ingest")
    genres = sorted({c.genre for c in catalog})
    log.info("catalog loaded: %d stories, %d genres", len(catalog), len(genres))
    llm = ChatOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key="not-needed",  # local llama.cpp servers ignore it
        model=config.LLM_MODEL,
        temperature=0,
        max_tokens=700,
        timeout=120,
        max_retries=0,
    )

    async def health() -> tuple[bool, bool]:
        async def llm_ok() -> bool:
            try:
                async with httpx.AsyncClient(timeout=3) as client:
                    return (await client.get(f"{config.LLM_BASE_URL}/models")).is_success
            except httpx.HTTPError:
                return False

        return tuple(await asyncio.gather(llm_ok(), asyncio.to_thread(store.healthy)))

    return Services(
        llm=llm,
        tools=build_tools(store, genres, config.TOP_K),
        router=Router([c.title for c in catalog], genres),
        sessions=Sessions(config.SESSION_TTL_MINUTES * 60),
        health=health,
    )


class ChatRequest(BaseModel):
    query: str = Field(max_length=MAX_QUERY_CHARS)
    session_id: str | None = None
    stream: bool = False

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query is empty")
        return value.strip()


async def _events(services: Services, request: ChatRequest) -> AsyncIterator[tuple[str, dict]]:
    """Runs one turn and stores it in the session when it succeeds."""
    session_id, history = services.sessions.open(request.session_id)
    route = services.router.route(request.query)
    log.info("chat request: route=%s", route.name)
    turn = run_turn(services.llm, services.tools, history, route, request.query)
    async for name, data in turn:
        if name != "done":
            yield name, data
            continue
        services.sessions.record(
            session_id,
            Turn(request.query, data.answer),
            [(s.story_id, s.title) for s in data.sources],
        )
        yield "done", {"session_id": session_id, **data.as_dict()}


def _sse(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def create_app(services: Services | None = None) -> FastAPI:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or load_services()
        yield

    app = FastAPI(title="Story AI API", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, __: RequestValidationError):
        message = f'Send JSON with a "query" string of 1 to {MAX_QUERY_CHARS} characters.'
        return JSONResponse({"error": message}, status_code=400)

    @app.get("/")
    async def page():
        return FileResponse(PAGE, media_type="text/html")

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request):
        events = _events(request.app.state.services, body)
        if body.stream:

            async def stream() -> AsyncIterator[str]:
                try:
                    async for name, data in events:
                        yield _sse(name, data)
                except Exception:
                    log.exception("chat failed")
                    yield _sse("error", {"error": UNAVAILABLE})

            return StreamingResponse(stream(), media_type="text/event-stream")
        try:
            async for name, data in events:
                if name == "done":
                    return JSONResponse(data)
            raise RuntimeError("the turn ended without an answer")
        except Exception:
            log.exception("chat failed")
            return JSONResponse({"error": UNAVAILABLE}, status_code=503)

    @app.delete("/sessions/{session_id}")
    async def delete_session(session_id: str, request: Request):
        found = request.app.state.services.sessions.delete(session_id)
        return Response(status_code=204 if found else 404)

    @app.get("/health")
    async def health(request: Request):
        llm, qdrant = await request.app.state.services.health()
        ok = llm and qdrant
        body = {"status": "ok" if ok else "degraded", "llm": llm, "qdrant": qdrant}
        return JSONResponse(body, status_code=200 if ok else 503)

    return app
