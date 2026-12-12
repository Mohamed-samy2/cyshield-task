from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from ..services.chat_service import ChatService
from ..services.classify_service import ClassifyService
from .deps import chat_service, classify_service
from .schemas import ChatRequest, ClassifyRequest, ClassifyResponse
from .sse import sse_response

router = APIRouter()


@router.get("/health")
async def health(request: Request, response: Response) -> dict[str, str | bool]:
    """200 only if both the LLM server and the story collection answer."""
    llm = await request.app.state.llm.healthy()
    qdrant = await request.app.state.store.healthy()
    if not (llm and qdrant):
        response.status_code = 503
    return {"status": "ok" if llm and qdrant else "degraded", "llm": llm, "qdrant": qdrant}


@router.post("/chat", response_class=StreamingResponse)
async def chat(
    body: ChatRequest, service: Annotated[ChatService, Depends(chat_service)]
) -> StreamingResponse:
    """Streams the answer as Server-Sent Events (see api/sse.py)."""
    history = [m.model_dump() for m in body.history]
    return sse_response(service.ask(body.question, history))


@router.post("/classify")
async def classify(
    body: ClassifyRequest, service: Annotated[ClassifyService, Depends(classify_service)]
) -> ClassifyResponse:
    prediction = await service.classify(body.story)
    return ClassifyResponse(genre=prediction.genre, confidence=prediction.confidence)
