import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.embeddings.fake import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt.tool_node import ToolRuntime
from langgraph.store.memory import InMemoryStore

from app.middleware.agent_middleware import (
    EXTERNAL_TOOL_NAMES,
    MODEL_CALL_RUN_LIMIT,
    PII_TYPES,
    SUMMARY_KEEP_MESSAGES,
    SUMMARY_TRIGGER_MESSAGES,
    TOOL_CALL_RUN_LIMIT,
    ToolErrorMiddleware,
)
from app.main import build_agent
from app.memory.long_term_memory import AgentMemory


def make_tool_request():
    return SimpleNamespace(
        tool_call={"name": "web_search", "id": "call-1", "args": {}},
        runtime=ToolRuntime(
            state={},
            context=None,
            config={},
            stream_writer=lambda _: None,
            tool_call_id="call-1",
            store=None,
        ),
        state={},
        tool=None,
    )


class ToolErrorMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    def test_sync_tool_failure_becomes_an_error_tool_message(self):
        middleware = ToolErrorMiddleware()
        request = make_tool_request()

        def fail(actual_request):
            self.assertIs(actual_request, request)
            raise RuntimeError("sensitive internal details")

        result = middleware.wrap_tool_call(request, fail)

        self.assertEqual(result.status, "error")
        self.assertEqual(result.name, "web_search")
        self.assertEqual(result.tool_call_id, "call-1")
        self.assertIn("RuntimeError", result.content)
        self.assertNotIn("sensitive internal details", result.content)

    async def test_async_agent_surfaces_tool_failure_after_retries(self):
        @tool
        def broken_search(query: str) -> str:
            """Search and return results."""
            raise RuntimeError(f"sensitive internal details for {query}")

        class ToolCallingFakeChatModel(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                if not tools:
                    raise AssertionError("The test model needs a tool to call.")
                del kwargs
                return self

        model = ToolCallingFakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "broken_search",
                            "args": {"query": "test"},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The search failed and is unavailable."),
            ]
        )
        agent = create_agent(
            model=model,
            tools=[broken_search],
            middleware=[
                ToolErrorMiddleware(),
                ToolRetryMiddleware(max_retries=0, on_failure="error"),
            ],
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Search"}]}
        )
        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].status, "error")
        self.assertIn("RuntimeError", tool_messages[0].content)
        self.assertNotIn(
            "sensitive internal details",
            tool_messages[0].content,
        )


class AgentMiddlewareWiringTests(unittest.TestCase):
    def test_build_agent_attaches_step_four_middleware(self):
        model = FakeListChatModel(responses=["unused"])
        memory = AgentMemory(
            user_id="test",
            store=InMemoryStore(
                index={
                    "embed": FakeEmbeddings(size=4),
                    "dims": 4,
                    "fields": ["text"],
                }
            ),
            checkpointer=InMemorySaver(),
        )

        with patch("app.agents.graph.create_agent") as create_agent:
            build_agent(model, [], memory)

        middleware = create_agent.call_args.kwargs["middleware"]
        self.assertEqual(
            [type(item) for item in middleware],
            [
                ModelRetryMiddleware,
                ToolErrorMiddleware,
                ToolRetryMiddleware,
                SummarizationMiddleware,
                ModelCallLimitMiddleware,
                ToolCallLimitMiddleware,
                *([PIIMiddleware] * len(PII_TYPES)),
                HumanInTheLoopMiddleware,
            ],
        )
        self.assertEqual(middleware[0].max_retries, 2)
        self.assertIn("failed after retries", middleware[0].on_failure(RuntimeError("secret")))
        self.assertEqual(middleware[2].max_retries, 2)
        self.assertEqual(middleware[2].on_failure, "error")
        self.assertEqual(middleware[3].trigger, ("messages", SUMMARY_TRIGGER_MESSAGES))
        self.assertEqual(middleware[3].keep, ("messages", SUMMARY_KEEP_MESSAGES))
        self.assertEqual(middleware[4].run_limit, MODEL_CALL_RUN_LIMIT)
        self.assertEqual(middleware[5].run_limit, TOOL_CALL_RUN_LIMIT)
        approval_middleware = middleware[-1]
        self.assertEqual(
            set(approval_middleware.interrupt_on),
            set(EXTERNAL_TOOL_NAMES),
        )
        self.assertNotIn("rag_knowledge_base", approval_middleware.interrupt_on)
        for pii_middleware in middleware[-len(PII_TYPES) - 1 : -1]:
            self.assertEqual(pii_middleware.strategy, "redact")
            self.assertTrue(pii_middleware.apply_to_input)
            self.assertTrue(pii_middleware.apply_to_output)
            self.assertTrue(pii_middleware.apply_to_tool_results)


if __name__ == "__main__":
    unittest.main()
