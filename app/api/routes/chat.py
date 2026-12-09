from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.dependencies import get_chat_service
from app.api.security import Principal, authenticated_user
from app.services.chat_service import ChatResult, ChatService

router = APIRouter(
    prefix="/api/chat",
    tags=["chat"],
    dependencies=[Depends(authenticated_user)],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    thread_id: str | None = Field(default=None, min_length=1, max_length=200)


class ApprovalDecision(BaseModel):
    type: Literal["approve", "edit", "reject"]
    query: str | None = Field(default=None, max_length=10_000)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=200)
    decisions: list[ApprovalDecision] = Field(min_length=1)


class ToolAction(BaseModel):
    tool: str
    arguments: dict[str, Any]


class ChatResponse(BaseModel):
    status: Literal["completed"] = "completed"
    thread_id: str
    answer: str


class ApprovalRequiredResponse(BaseModel):
    status: Literal["approval_required"] = "approval_required"
    thread_id: str
    actions: list[ToolAction]


ChatResultResponse = ChatResponse | ApprovalRequiredResponse


def _response(result: ChatResult) -> ChatResultResponse:
    if result.actions is not None:
        return ApprovalRequiredResponse(
            thread_id=result.thread_id,
            actions=result.actions,
        )
    if result.answer is None:
        raise RuntimeError("The agent returned neither an answer nor pending actions.")
    return ChatResponse(thread_id=result.thread_id, answer=result.answer)


@router.post("", response_model=ChatResultResponse)
async def chat(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
    user: Principal = Depends(authenticated_user),
) -> ChatResultResponse:
    thread_id = (request.thread_id or uuid4().hex).strip()
    if not thread_id:
        raise HTTPException(status_code=422, detail="thread_id must not be empty.")
    try:
        result = await service.submit(request.message, thread_id, user.user_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _response(result)


@router.post("/approve", response_model=ChatResultResponse)
async def approve(
    request: ApprovalRequest,
    service: ChatService = Depends(get_chat_service),
    user: Principal = Depends(authenticated_user),
) -> ChatResultResponse:
    try:
        result = await service.approve(
            request.thread_id,
            [decision.model_dump(exclude_none=True) for decision in request.decisions],
            user.user_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except LookupError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return _response(result)
