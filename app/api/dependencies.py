from fastapi import Request

from app.services.chat_service import ChatService


def get_chat_service(request: Request) -> ChatService:
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        raise RuntimeError("The chat service is not initialized.")
    return service
