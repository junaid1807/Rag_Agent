from contextlib import asynccontextmanager
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings.fake import FakeEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Interrupt

from app.api.dependencies import get_chat_service
from app.api.security import API_KEYS_ENV
from app.main import app
from app.services.chat_service import (
    ChatService,
    ChatResult,
    _build_decisions,
    _interrupt_actions,
    _public_actions,
)


class FakeChatService:
    async def submit(self, prompt, thread_id, user_id):
        return ChatResult(
            thread_id=thread_id,
            actions=[
                {
                    "tool": "web_search",
                    "arguments": {"query": "RAG deployment"},
                }
            ],
        )

    async def approve(self, thread_id, decisions, user_id):
        return ChatResult(thread_id=thread_id, answer="Agent response")


class ApiRouteTests(unittest.TestCase):
    def setUp(self):
        @asynccontextmanager
        async def test_lifespan(application):
            application.state.test_lifespan = True
            yield

        self.original_lifespan = app.router.lifespan_context
        app.router.lifespan_context = test_lifespan
        app.dependency_overrides[get_chat_service] = lambda: FakeChatService()
        env = patch.dict(os.environ, {API_KEYS_ENV: "tester:test-key"})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app, headers={"X-API-Key": "test-key"})

    def tearDown(self):
        app.dependency_overrides.clear()
        app.router.lifespan_context = self.original_lifespan

    def test_health_route(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_frontend_origin_can_call_api_with_api_key_header(self):
        response = self.client.options(
            "/api/chat",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://localhost:5173",
        )
        self.assertIn(
            "x-api-key",
            response.headers["access-control-allow-headers"].lower(),
        )

    def test_unknown_frontend_origin_is_not_allowed(self):
        response = self.client.options(
            "/api/chat",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )

        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_chat_and_approval_routes(self):
        pending = self.client.post(
            "/api/chat",
            json={"message": "Search for RAG deployment"},
        )

        self.assertEqual(pending.status_code, 200)
        pending_body = pending.json()
        self.assertEqual(pending_body["status"], "approval_required")
        self.assertEqual(pending_body["actions"][0]["tool"], "web_search")

        completed = self.client.post(
            "/api/chat/approve",
            json={
                "thread_id": pending_body["thread_id"],
                "decisions": [{"type": "approve"}],
            },
        )

        self.assertEqual(completed.status_code, 200)
        self.assertEqual(completed.json()["status"], "completed")
        self.assertEqual(completed.json()["answer"], "Agent response")


class ApiApprovalTests(unittest.TestCase):
    def test_approval_sanitizes_exposed_and_approved_queries(self):
        interrupt = Interrupt(
            value={
                "action_requests": [
                    {
                        "name": "web_search",
                        "args": {"query": "contact person@example.com"},
                    }
                ],
                "review_configs": [
                    {"allowed_decisions": ["approve", "edit", "reject"]}
                ],
            }
        )
        actions = _interrupt_actions([interrupt])

        self.assertEqual(
            _public_actions(actions)[0]["arguments"]["query"],
            "contact [REDACTED_EMAIL]",
        )
        self.assertEqual(
            _build_decisions(actions, [{"type": "approve"}]),
            [
                {
                    "type": "edit",
                    "edited_action": {
                        "name": "web_search",
                        "args": {"query": "contact [REDACTED_EMAIL]"},
                    },
                }
            ],
        )

    def test_approval_requires_one_decision_per_action(self):
        interrupt = Interrupt(
            value={
                "action_requests": [
                    {"name": "web_search", "args": {"query": "RAG"}},
                ],
                "review_configs": [
                    {"allowed_decisions": ["approve", "reject"]},
                ],
            }
        )

        with self.assertRaisesRegex(ValueError, "exactly one decision"):
            _build_decisions(_interrupt_actions([interrupt]), [])


class ChatServiceApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_pending_action_can_be_approved_and_resumed(self):
        interrupt = Interrupt(
            value={
                "action_requests": [
                    {
                        "name": "web_search",
                        "args": {"query": "contact person@example.com"},
                    }
                ],
                "review_configs": [
                    {"allowed_decisions": ["approve", "edit", "reject"]}
                ],
            }
        )
        snapshot = SimpleNamespace(
            tasks=[SimpleNamespace(interrupts=(interrupt,))],
            values={"messages": [HumanMessage(content="Search for a contact")]},
        )

        class FakeAgent:
            async def ainvoke(self, inputs, config):
                if isinstance(inputs, Command):
                    self.resumed_with = inputs
                    return {"messages": [AIMessage(content="Search result")]}
                return {"__interrupt__": (interrupt,)}

            async def aget_state(self, config):
                return snapshot

        fake_agent = FakeAgent()

        @asynccontextmanager
        async def fake_mcp_tools_session():
            yield []

        store = InMemoryStore(
            index={
                "embed": FakeEmbeddings(size=4),
                "dims": 4,
                "fields": ["text"],
            }
        )
        service = ChatService(store, InMemorySaver())
        with (
            patch("app.services.chat_service.mcp_tools_session", fake_mcp_tools_session),
            patch("app.services.chat_service.create_chat_model"),
            patch("app.services.chat_service.build_agent", return_value=fake_agent),
        ):
            pending = await service.submit("Search for a contact", "thread-1", "alice")
            completed = await service.approve(
                "thread-1",
                [{"type": "approve"}],
                "alice",
            )

        self.assertEqual(
            pending.actions[0]["arguments"]["query"],
            "contact [REDACTED_EMAIL]",
        )
        self.assertEqual(completed.answer, "Search result")
        self.assertEqual(
            fake_agent.resumed_with.resume["decisions"][0]["edited_action"]["args"][
                "query"
            ],
            "contact [REDACTED_EMAIL]",
        )
