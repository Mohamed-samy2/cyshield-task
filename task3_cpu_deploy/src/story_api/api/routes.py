from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from ..services.chat_service import ChatService
from ..services.classify_service import ClassifyService
from .deps import chat_service, classify_service
from .schemas import ChatRequest, ClassifyRequest, ClassifyResponse
from .sse import sse_response

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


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
    return ClassifyResponse(genre=await service.classify(body.story))
