from typing import cast

from fastapi import Request

from ..services.chat_service import ChatService
from ..services.classify_service import ClassifyService


def chat_service(request: Request) -> ChatService:
    return cast(ChatService, request.app.state.chat)


def classify_service(request: Request) -> ClassifyService:
    return cast(ClassifyService, request.app.state.classify)
