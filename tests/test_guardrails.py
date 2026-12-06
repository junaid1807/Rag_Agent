import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain.agents import create_agent
from langchain_core.embeddings.fake import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.main import run_agent_turn
from app.memory.long_term_memory import AgentMemory
from app.middleware.agent_middleware import build_agent_middleware, redact_pii_text


def make_memory() -> AgentMemory:
    return AgentMemory(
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


class GuardrailTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_turn_uses_a_named_monitoring_trace(self):
        class RecordingAgent:
            async def ainvoke(self, inputs, config):
                self.config = config
                return {"messages": [SimpleNamespace(content="Answer.")]}

        agent = RecordingAgent()
        memory = make_memory()

        await run_agent_turn(agent, memory, "thread-trace", "A question.")

        self.assertEqual(agent.config["run_name"], "rag-agent-turn")
        self.assertEqual(agent.config["tags"], ["rag-agent", "agent-turn"])
        self.assertEqual(agent.config["configurable"]["thread_id"], "thread-trace")

    def test_pii_helper_redacts_supported_pii_types(self):
        text = (
            "Email alice@example.com, card 4111 1111 1111 1111, "
            "IP 192.0.2.1, MAC 00:1A:2B:3C:4D:5E."
        )

        redacted = redact_pii_text(text)

        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertIn("[REDACTED_CREDIT_CARD]", redacted)
        self.assertIn("[REDACTED_IP]", redacted)
        self.assertIn("[REDACTED_MAC_ADDRESS]", redacted)
        self.assertNotIn("alice@example.com", redacted)
        self.assertNotIn("4111 1111 1111 1111", redacted)

    async def test_pii_is_redacted_from_model_output_and_episode_memory(self):
        memory = make_memory()
        model = FakeListChatModel(
            responses=["I will contact alice@example.com."]
        )
        agent = create_agent(
            model=model,
            tools=[],
            middleware=build_agent_middleware(model),
            checkpointer=memory.checkpointer,
            store=memory.store,
        )

        answer = await run_agent_turn(
            agent,
            memory,
            "thread-pii",
            "My email is alice@example.com.",
        )

        self.assertNotIn("alice@example.com", answer)
        self.assertIn("[REDACTED_EMAIL]", answer)
        episodes = memory.store.search(
            ("users", "test", "episodic"),
            limit=1,
        )
        self.assertEqual(len(episodes), 1)
        self.assertNotIn("alice@example.com", episodes[0].value["text"])
        self.assertIn("[REDACTED_EMAIL]", episodes[0].value["text"])

    async def test_cli_approval_edit_and_rejection_resume_agent_safely(self):
        cases = [
            ("approve", ["a"], "original query", ["original query"]),
            (
                "approve-redacts-pii",
                ["a"],
                "alice@example.com",
                ["[REDACTED_EMAIL]"],
            ),
            (
                "edit",
                ["e", "alice@example.com"],
                "original query",
                ["[REDACTED_EMAIL]"],
            ),
            ("reject", ["r"], "original query", []),
        ]
        for case_name, inputs, proposed_query, expected_queries in cases:
            with self.subTest(decision=case_name):
                executed_queries: list[str] = []

                @tool
                def web_search(query: str) -> str:
                    """Search the web and return matching results."""
                    executed_queries.append(query)
                    return f"Results for {query}"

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
                                    "name": "web_search",
                                    "args": {"query": proposed_query},
                                    "id": "call-1",
                                    "type": "tool_call",
                                }
                            ],
                        ),
                        AIMessage(content="Search handling is complete."),
                    ]
                )
                memory = make_memory()
                agent = create_agent(
                    model=model,
                    tools=[web_search],
                    middleware=build_agent_middleware(model),
                    checkpointer=memory.checkpointer,
                    store=memory.store,
                )

                with patch(
                    "app.main._read_console_input",
                    new_callable=AsyncMock,
                ) as read_input:
                    read_input.side_effect = inputs
                    answer = await run_agent_turn(
                        agent,
                        memory,
                        f"thread-{case_name}",
                        "Search for a topic.",
                    )

                self.assertEqual(answer, "Search handling is complete.")
                self.assertEqual(executed_queries, expected_queries)


if __name__ == "__main__":
    unittest.main()
