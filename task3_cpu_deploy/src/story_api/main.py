"""App factory and wiring. Run: uvicorn story_api.main:app"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .config import get_settings
from .llm import build_llm
from .services.chat_service import ChatService
from .services.classify_service import ClassifyService, load_classifier_config
from .tools import build_tools
from .vectordb import build_store

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    classifier = load_classifier_config(settings.classifier_config)
    genres = classifier.genres
    llm, store = build_llm(settings), build_store(settings)
    app.state.llm, app.state.store = llm, store
    app.state.chat = ChatService(llm, build_tools(store, genres), genres, settings)
    app.state.classify = ClassifyService(llm, classifier)
    yield
    await llm.close()
    await store.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Story AI (CPU)", lifespan=lifespan)
    app.include_router(router, prefix="/api")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
