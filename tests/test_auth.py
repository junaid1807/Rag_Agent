import os
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings.fake import FakeEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Interrupt

from app.api.dependencies import get_chat_service
from app.api.security import API_KEYS_ENV, load_api_keys, require_api_keys
from app.main import app
from app.services.chat_service import ChatResult, ChatService, scoped_thread_id


class RecordingChatService:
    def __init__(self):
        self.calls = []

    async def submit(self, prompt, thread_id, user_id):
        self.calls.append(("submit", thread_id, user_id))
        return ChatResult(thread_id=thread_id, answer="ok")

    async def approve(self, thread_id, decisions, user_id):
        self.calls.append(("approve", thread_id, user_id))
        return ChatResult(thread_id=thread_id, answer="ok")


class ApiKeyAuthTests(unittest.TestCase):
    def setUp(self):
        @asynccontextmanager
        async def test_lifespan(application):
            yield

        self.service = RecordingChatService()
        self.original_lifespan = app.router.lifespan_context
        app.router.lifespan_context = test_lifespan
        app.dependency_overrides[get_chat_service] = lambda: self.service
        self.env = patch.dict(os.environ, {API_KEYS_ENV: "alice:key-a,bob:key-b"})
        self.env.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.clear()
        app.router.lifespan_context = self.original_lifespan
        self.env.stop()

    def test_health_route_remains_public(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

    def test_chat_and_approval_require_a_valid_key(self):
        chat = self.client.post("/api/chat", json={"message": "hi"})
        approve = self.client.post(
            "/api/chat/approve",
            json={"thread_id": "t1", "decisions": [{"type": "approve"}]},
        )
        self.assertEqual(chat.status_code, 401)
        self.assertEqual(approve.status_code, 401)
        self.assertEqual(self.service.calls, [])

    def test_key_selects_identity_and_body_cannot_override_it(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "hi", "thread_id": "t1", "user_id": "bob"},
            headers={"X-API-Key": "key-a"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.service.calls[-1], ("submit", "t1", "alice"))

    def test_unconfigured_keys_return_503_and_fail_startup_check(self):
        with patch.dict(os.environ, {API_KEYS_ENV: ""}):
            response = self.client.post(
                "/api/chat",
                json={"message": "hi"},
                headers={"X-API-Key": "key-a"},
            )
            self.assertEqual(response.status_code, 503)
            with self.assertRaises(RuntimeError):
                require_api_keys()

    def test_key_configuration_rejects_bad_or_ambiguous_entries(self):
        with patch.dict(os.environ, {API_KEYS_ENV: "alice:key-a,bob:k:with:colons"}):
            self.assertEqual(
                load_api_keys(),
                {"alice": "key-a", "bob": "k:with:colons"},
            )
        for invalid in (
            "alice",
            "alice:",
            ":key",
            "bad user:key",
            "alice:key-a,alice:key-b",
            "alice:shared,bob:shared",
        ):
            with self.subTest(value=invalid), patch.dict(
                os.environ, {API_KEYS_ENV: invalid}
            ):
                with self.assertRaises(RuntimeError):
                    load_api_keys()


class UserThreadIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_users_cannot_approve_each_others_threads(self):
        interrupt = Interrupt(
            value={
                "action_requests": [
                    {"name": "web_search", "args": {"query": "RAG"}}
                ],
                "review_configs": [
                    {"allowed_decisions": ["approve", "edit", "reject"]}
                ],
            }
        )

        class FakeAgent:
            pending_thread = None

            async def ainvoke(self, inputs, config):
                thread_id = config["configurable"]["thread_id"]
                if isinstance(inputs, Command):
                    self.resumed_thread = thread_id
                    return {"messages": [AIMessage(content="done")]}
                self.pending_thread = thread_id
                return {"__interrupt__": (interrupt,)}

            async def aget_state(self, config):
                has_pending = (
                    config["configurable"]["thread_id"] == self.pending_thread
                )
                return SimpleNamespace(
                    tasks=[SimpleNamespace(interrupts=(interrupt,))] if has_pending else [],
                    values={"messages": [HumanMessage(content="Search RAG")]},
                )

        @asynccontextmanager
        async def fake_mcp_tools_session():
            yield []

        store = InMemoryStore(
            index={"embed": FakeEmbeddings(size=4), "dims": 4, "fields": ["text"]}
        )
        agent = FakeAgent()
        service = ChatService(store, InMemorySaver())
        with (
            patch("app.services.chat_service.mcp_tools_session", fake_mcp_tools_session),
            patch("app.services.chat_service.create_chat_model"),
            patch("app.services.chat_service.build_agent", return_value=agent),
        ):
            pending = await service.submit("Search RAG", "t1", "alice")
            self.assertEqual(pending.thread_id, "t1")
            self.assertEqual(agent.pending_thread, scoped_thread_id("alice", "t1"))

            with self.assertRaises(LookupError):
                await service.approve("t1", [{"type": "approve"}], "bob")

            completed = await service.approve(
                "t1", [{"type": "approve"}], "alice"
            )

        self.assertEqual(completed.answer, "done")
        self.assertEqual(agent.resumed_thread, "alice:t1")


if __name__ == "__main__":
    unittest.main()
