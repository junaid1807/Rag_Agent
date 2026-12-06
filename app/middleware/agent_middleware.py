from collections.abc import Awaitable, Callable
from typing import Any, TypeAlias

from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
    ToolRetryMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langgraph.types import Command

ToolCallResult: TypeAlias = ToolMessage | Command[Any]
ToolCallHandler: TypeAlias = Callable[[ToolCallRequest], ToolCallResult]
AsyncToolCallHandler: TypeAlias = Callable[
    [ToolCallRequest], Awaitable[ToolCallResult]
]

MODEL_CALL_RUN_LIMIT = 10
TOOL_CALL_RUN_LIMIT = 6
SUMMARY_TRIGGER_MESSAGES = 10
SUMMARY_KEEP_MESSAGES = 4
EXTERNAL_TOOL_NAMES = ("web_search", "arxiv_search", "wikipedia_search")
PII_TYPES = ("email", "credit_card", "ip", "mac_address")


def _model_retry_failure(error: Exception) -> str:
    status_code = getattr(error, "status_code", None)

    response = getattr(error, "response", None)

    response_body = None
    if response is not None:
        try:
            response_body = response.text
        except Exception:
            response_body = str(response)

    print("\n========== GROQ API ERROR ==========")
    print("Error Type:", type(error).__name__)
    print("Status Code:", status_code)
    print("Error Message:", str(error))
    print("Response Body:", response_body)
    print("===================================\n")

    return (
        f"The model request failed after retries "
        f"({type(error).__name__}, HTTP {status_code}). "
        "Please try again."
    )


class ToolErrorMiddleware(AgentMiddleware):
    def _error_message(
        self,
        request: ToolCallRequest,
        error: Exception,
    ) -> ToolMessage:
        tool_name = request.tool_call["name"]
        return ToolMessage(
            content=(
                f"Tool '{tool_name}' failed ({type(error).__name__}). "
                "Its result is unavailable; do not claim it succeeded."
            ),
            name=tool_name,
            tool_call_id=request.tool_call["id"],
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: ToolCallHandler,
    ) -> ToolCallResult:
        try:
            return handler(request)
        except Exception as error:
            return self._error_message(request, error)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: AsyncToolCallHandler,
    ) -> ToolCallResult:
        try:
            return await handler(request)
        except Exception as error:
            return self._error_message(request, error)


def redact_pii_text(text: str) -> str:
    redacted_text = text
    for pii_type in PII_TYPES:
        detector = PIIMiddleware(pii_type, strategy="redact").detector
        matches = detector(redacted_text)
        for match in sorted(
            matches,
            key=lambda item: item["start"],
            reverse=True,
        ):
            replacement = f"[REDACTED_{match['type'].upper()}]"
            redacted_text = (
                redacted_text[: match["start"]]
                + replacement
                + redacted_text[match["end"] :]
            )
    return redacted_text


def build_agent_middleware(
    model: BaseChatModel,
) -> list[AgentMiddleware]:
    return [
        ModelRetryMiddleware(
            max_retries=2,
            on_failure=_model_retry_failure,
        ),
        ToolErrorMiddleware(),
        ToolRetryMiddleware(
            max_retries=2,
            on_failure="error",
            initial_delay=0.5,
            max_delay=4.0,
        ),
        SummarizationMiddleware(
            model,
            trigger=("messages", SUMMARY_TRIGGER_MESSAGES),
            keep=("messages", SUMMARY_KEEP_MESSAGES),
        ),
        ModelCallLimitMiddleware(
            run_limit=MODEL_CALL_RUN_LIMIT,
            exit_behavior="end",
        ),
        ToolCallLimitMiddleware(
            run_limit=TOOL_CALL_RUN_LIMIT,
            exit_behavior="end",
        ),
        *[
            PIIMiddleware(
                pii_type,
                strategy="redact",
                apply_to_input=True,
                apply_to_output=True,
                apply_to_tool_results=True,
            )
            for pii_type in PII_TYPES
        ],
        HumanInTheLoopMiddleware(
            {
                tool_name: {
                    "allowed_decisions": ["approve", "edit", "reject"],
                }
                for tool_name in EXTERNAL_TOOL_NAMES
            }
        ),
    ]
