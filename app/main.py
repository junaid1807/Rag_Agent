import argparse
import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command, Interrupt
from sqlalchemy import create_engine

from app.agents.graph import build_agent
from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.security import require_api_keys
from app.db.config import (
    checkpoint_connection_string,
    database_url_from_environment,
)
from app.db.memory_store import PostgresMemoryStore
from app.llm.client import MODEL_NAME, create_chat_model
from app.memory.long_term_memory import AgentMemory
from app.middleware.agent_middleware import redact_pii_text
from app.services.chat_service import (
    ChatService,
    agent_config,
    prepare_agent_turn,
)
from app.tools.mcp.client import mcp_tools_session


def _ensure_async_postgres_event_loop() -> None:
    loop = asyncio.get_running_loop()
    if os.name == "nt" and isinstance(loop, asyncio.ProactorEventLoop):
        raise RuntimeError(
            "AsyncPostgresSaver requires a SelectorEventLoop on Windows, but the "
            "MCP stdio transport requires ProactorEventLoop. Run persistent "
            "PostgreSQL mode under WSL/Linux."
        )


@asynccontextmanager
async def lifespan(application: FastAPI):
    load_dotenv()
    require_api_keys()
    os.environ.setdefault("LANGSMITH_PROJECT", "rag-agent")
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

    _ensure_async_postgres_event_loop()
    database_url = database_url_from_environment()
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        memory_store = PostgresMemoryStore(engine)
        async with AsyncPostgresSaver.from_conn_string(
            checkpoint_connection_string(database_url)
        ) as checkpointer:
            await checkpointer.setup()
            application.state.chat_service = ChatService(memory_store, checkpointer)
            yield
    finally:
        engine.dispose()


app = FastAPI(title="Rag Agent API", lifespan=lifespan)
frontend_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)
app.include_router(health_router)
app.include_router(chat_router)


async def _read_console_input(prompt: str) -> str:
    return await asyncio.to_thread(input, prompt)


async def _review_tool_action(
    action_request: dict[str, Any],
    allowed_decisions: list[str],
) -> dict[str, Any]:
    tool_name = action_request["name"]
    original_tool_args = action_request["args"]
    tool_args = dict(original_tool_args)
    if isinstance(tool_args.get("query"), str):
        tool_args["query"] = redact_pii_text(tool_args["query"])
    if tool_args != original_tool_args:
        print("Detected PII was redacted from the proposed query.")
    print(f"Approval requested for {tool_name} with args: {tool_args}")
    while True:
        choice = (
            await _read_console_input(
                "Choose [a]pprove, [e]dit query, or [r]eject: "
            )
        ).strip().casefold()
        if choice in {"a", "approve"} and "approve" in allowed_decisions:
            if tool_args != original_tool_args:
                return {
                    "type": "edit",
                    "edited_action": {
                        "name": tool_name,
                        "args": tool_args,
                    },
                }
            return {"type": "approve"}
        if choice in {"r", "reject"} and "reject" in allowed_decisions:
            return {
                "type": "reject",
                "message": "Rejected by the user; do not retry unless explicitly asked.",
            }
        if choice in {"e", "edit"} and "edit" in allowed_decisions:
            if "query" not in tool_args:
                print("This tool action has no editable query.")
                continue
            query = (
                await _read_console_input(
                    f"Replacement query [{tool_args['query']}]: "
                )
            ).strip()
            if not query:
                print("The replacement query must not be empty.")
                continue
            sanitized_query = redact_pii_text(query)
            if sanitized_query != query:
                print("Detected PII was redacted from the query before execution.")
            edited_args = dict(tool_args)
            edited_args["query"] = sanitized_query
            return {
                "type": "edit",
                "edited_action": {
                    "name": tool_name,
                    "args": edited_args,
                },
            }
        print("Please choose an allowed action: approve, edit, or reject.")


async def _review_interrupt(interrupt: Interrupt) -> list[dict[str, Any]]:
    interrupt_value = interrupt.value
    if not isinstance(interrupt_value, dict):
        raise RuntimeError("The tool approval interrupt had an invalid payload.")

    action_requests = interrupt_value.get("action_requests")
    review_configs = interrupt_value.get("review_configs")
    if (
        not isinstance(action_requests, list)
        or not isinstance(review_configs, list)
        or len(action_requests) != len(review_configs)
    ):
        raise RuntimeError("The tool approval interrupt had mismatched actions.")

    decisions = []
    for action_request, review_config in zip(
        action_requests,
        review_configs,
        strict=True,
    ):
        decisions.append(
            await _review_tool_action(
                action_request,
                review_config["allowed_decisions"],
            )
        )
    return decisions


async def _invoke_with_tool_review(
    agent: Any,
    inputs: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    result = await agent.ainvoke(inputs, config=config)
    while interrupts := result.get("__interrupt__", ()):
        decisions = []
        for interrupt in interrupts:
            decisions.extend(await _review_interrupt(interrupt))
        if not decisions:
            raise RuntimeError("The tool approval interrupt contained no decisions.")
        result = await agent.ainvoke(
            Command(resume={"decisions": decisions}),
            config=config,
        )
    return result


async def run_agent_turn(
    agent,
    memory: AgentMemory,
    thread_id: str,
    prompt: str,
) -> str:
    safe_prompt, message = prepare_agent_turn(prompt, memory, thread_id)
    result = await _invoke_with_tool_review(
        agent,
        {"messages": [{"role": "user", "content": message}]},
        agent_config(memory, thread_id),
    )
    answer = str(result["messages"][-1].content)
    memory.record_episode(thread_id, safe_prompt, answer)
    return answer


async def run_prompt(
    prompt: str,
    memory: AgentMemory,
    thread_id: str,
) -> str:
    model = create_chat_model()
    async with mcp_tools_session() as tools:
        agent = build_agent(model, tools, memory)
        return await run_agent_turn(agent, memory, thread_id, prompt)


async def run_interactive(memory: AgentMemory, thread_id: str) -> None:
    model = create_chat_model()
    async with mcp_tools_session() as tools:
        agent = build_agent(model, tools, memory)
        print("Chat ready. Commands: /remember <fact>, /memories, /quit")
        while True:
            try:
                prompt = await asyncio.to_thread(input, "You> ")
            except EOFError:
                print()
                return

            prompt = prompt.strip()
            if not prompt:
                continue
            command, _, argument = prompt.partition(" ")
            if command.casefold() in {"/quit", "/exit"}:
                return
            if command.casefold() == "/remember":
                if not argument.strip():
                    print("Usage: /remember <fact or preference>")
                    continue
                safe_fact = redact_pii_text(argument)
                if safe_fact != argument:
                    print("Detected PII was redacted before saving.")
                memory.remember_semantic(safe_fact)
                print("Saved semantic memory.")
                continue
            if command.casefold() == "/memories":
                memories = memory.list_semantic_memories()
                print(
                    "\n".join(f"- {item}" for item in memories)
                    if memories
                    else "No semantic memories saved in this process."
                )
                continue

            answer = await run_agent_turn(agent, memory, thread_id, prompt)
            print(f"Assistant> {answer}")


async def discover_mcp_tool_names() -> list[str]:
    async with mcp_tools_session() as tools:
        return sorted(tool.name for tool in tools)


async def run_persistent_mode(
    args: argparse.Namespace,
    database_url: str,
    memory_store: PostgresMemoryStore,
) -> None:
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
    _ensure_async_postgres_event_loop()
    async with AsyncPostgresSaver.from_conn_string(
        checkpoint_connection_string(database_url)
    ) as checkpointer:
        await checkpointer.setup()
        memory = AgentMemory(
            user_id=args.user_id,
            store=memory_store,
            checkpointer=checkpointer,
        )
        if args.interactive:
            thread_id = args.thread_id or f"interactive:{memory.user_id}"
            await run_interactive(memory, thread_id)
            return
        if args.prompt is not None:
            thread_id = args.thread_id or f"prompt:{memory.user_id}"
            print(await run_prompt(args.prompt, memory, thread_id))
            return
        raise ValueError("A persistent run requires --prompt or --interactive.")


def main() -> None:
    load_dotenv()
    os.environ.setdefault("LANGSMITH_PROJECT", "rag-agent")

    parser = argparse.ArgumentParser(
        description="Run the Rag_Agent Groq client with MCP tools."
    ) #argparse to accept command-line arguments.
    action = parser.add_mutually_exclusive_group(required=True) # select one
    action.add_argument( #1 args
        "--check",
        action="store_true",
        help="Validate the model configuration and discover MCP tools.",
    )
    action.add_argument( #2 args
        "--prompt",
        help="Ask a question in the user's persistent default thread.",
    )
    action.add_argument(
        "--interactive",
        action="store_true",
        help="Start or resume a persistent multi-turn chat.",
    )
    parser.add_argument(
        "--user-id",
        default="local",
        help="Namespace for semantic and episodic memories (default: local).",
    )
    parser.add_argument(
        "--database-url",
        help="PostgreSQL SQLAlchemy URL (default: DATABASE_URL or POSTGRES_PASSWORD).",
    )
    parser.add_argument(
        "--thread-id",
        help="Conversation thread ID (defaults to a persistent ID for this user and mode).",
    )
    args = parser.parse_args()

    if args.check: # if check ->
        create_chat_model()
        tool_names = asyncio.run(discover_mcp_tool_names())
        print(f"Groq client ready: {MODEL_NAME}")
        print("MCP tools: " + ", ".join(tool_names))
        return

    database_url = args.database_url or database_url_from_environment()
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        memory_store = PostgresMemoryStore(engine)
        asyncio.run(run_persistent_mode(args, database_url, memory_store))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
