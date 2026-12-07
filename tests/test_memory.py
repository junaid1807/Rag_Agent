import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain.agents import create_agent
from langchain_core.embeddings.fake import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy import create_engine

from app.main import run_agent_turn
from app.db import Base
from app.db.memory_store import PostgresMemoryStore
from app.memory.long_term_memory import AgentMemory, SQLiteMemoryStore


class AgentMemoryTests(unittest.TestCase):
    def setUp(self):
        store = InMemoryStore(
            index={
                "embed": FakeEmbeddings(size=4),
                "dims": 4,
                "fields": ["text"],
            }
        )
        self.alice = AgentMemory(
            user_id="alice",
            store=store,
            checkpointer=InMemorySaver(),
        )
        self.bob = AgentMemory(
            user_id="bob",
            store=store,
            checkpointer=InMemorySaver(),
        )

    def test_semantic_and_episodic_memories_are_searchable_per_user(self):
        self.alice.remember_semantic("Prefers concise answers.")
        self.alice.record_episode(
            "thread-1",
            "How does FAISS search vectors?",
            "It searches vector embeddings for similar content.",
        )

        context = self.alice.retrieve_context(
            "vector search",
            thread_id="thread-1",
        )

        self.assertIn("Prefers concise answers.", context)
        self.assertIn("FAISS", context)
        self.assertEqual(
            self.bob.retrieve_context("vector search", thread_id="thread-1"),
            "",
        )

    def test_semantic_memory_listing(self):
        self.alice.remember_semantic("Uses Python for the RAG project.")

        self.assertEqual(
            self.alice.list_semantic_memories(),
            ["Uses Python for the RAG project."],
        )

    def test_sqlite_store_restores_semantic_and_episodic_memories(self):
        with TemporaryDirectory() as directory:
            database_path = Path(directory) / "memory.sqlite3"
            first_memory = AgentMemory(
                user_id="alice",
                store=SQLiteMemoryStore(
                    database_path,
                    embeddings=FakeEmbeddings(size=4),
                ),
            )
            first_memory.remember_semantic("My name is Muhammed Junaid.")
            first_memory.record_episode(
                "thread-1",
                "What is my name?",
                "Your name is Muhammed Junaid.",
            )

            restored_memory = AgentMemory(
                user_id="alice",
                store=SQLiteMemoryStore(
                    database_path,
                    embeddings=FakeEmbeddings(size=4),
                ),
            )

            self.assertEqual(
                restored_memory.list_semantic_memories(),
                ["My name is Muhammed Junaid."],
            )
            self.assertIn(
                "Your name is Muhammed Junaid.",
                restored_memory.retrieve_context(
                    "What is my name?",
                    thread_id="thread-1",
                ),
            )
            self.assertEqual(
                AgentMemory(
                    user_id="bob",
                    store=SQLiteMemoryStore(
                        database_path,
                        embeddings=FakeEmbeddings(size=4),
                    ),
                ).retrieve_context(
                    "What is my name?",
                    thread_id="thread-1",
                ),
                "",
            )

    def test_postgres_store_restores_semantic_and_episodic_memories(self):
        engine = create_engine("sqlite://")
        try:
            Base.metadata.create_all(engine)
            first_memory = AgentMemory(
                user_id="alice",
                store=PostgresMemoryStore(
                    engine,
                    embeddings=FakeEmbeddings(size=4),
                ),
            )
            first_memory.remember_semantic("My name is Muhammed Junaid.")
            first_memory.record_episode(
                "thread-1",
                "What is my name?",
                "Your name is Muhammed Junaid.",
            )

            restored_memory = AgentMemory(
                user_id="alice",
                store=PostgresMemoryStore(
                    engine,
                    embeddings=FakeEmbeddings(size=4),
                ),
            )

            self.assertEqual(
                restored_memory.list_semantic_memories(),
                ["My name is Muhammed Junaid."],
            )
            self.assertIn(
                "Your name is Muhammed Junaid.",
                restored_memory.retrieve_context(
                    "What is my name?",
                    thread_id="thread-1",
                ),
            )
            self.assertEqual(
                AgentMemory(
                    user_id="bob",
                    store=PostgresMemoryStore(
                        engine,
                        embeddings=FakeEmbeddings(size=4),
                    ),
                ).retrieve_context(
                    "What is my name?",
                    thread_id="thread-1",
                ),
                "",
            )
        finally:
            engine.dispose()


class CheckpointMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_turn_uses_and_records_long_term_memory(self):
        memory = AgentMemory(
            user_id="alice",
            store=InMemoryStore(
                index={
                    "embed": FakeEmbeddings(size=4),
                    "dims": 4,
                    "fields": ["text"],
                }
            ),
            checkpointer=InMemorySaver(),
        )
        memory.remember_semantic("Prefers concise answers.")
        agent = create_agent(
            model=FakeListChatModel(responses=["A concise answer."]),
            tools=[],
            checkpointer=memory.checkpointer,
            store=memory.store,
        )

        answer = await run_agent_turn(
            agent,
            memory,
            "chat-1",
            "How should you answer me?",
        )

        self.assertEqual(answer, "A concise answer.")
        context = memory.retrieve_context(
            "What response style?",
            thread_id="chat-1",
        )
        self.assertIn("Prefers concise answers.", context)
        self.assertIn("How should you answer me?", context)

    async def test_same_thread_restores_prior_messages(self):
        memory = AgentMemory(
            user_id="alice",
            store=InMemoryStore(),
            checkpointer=InMemorySaver(),
        )
        agent = create_agent(
            model=FakeListChatModel(responses=["First reply.", "Second reply."]),
            tools=[],
            checkpointer=memory.checkpointer,
            store=memory.store,
        )
        config = {
            "configurable": {
                "thread_id": "chat-1",
                "user_id": memory.user_id,
            }
        }

        await agent.ainvoke(
            {"messages": [{"role": "user", "content": "First question."}]},
            config,
        )
        await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Second question."}]},
            config,
        )

        state = await agent.aget_state(config)
        self.assertEqual(len(state.values["messages"]), 4)

    async def test_sqlite_checkpointer_restores_thread_after_reopening(self):
        with TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "checkpoints.sqlite3")
            config = {"configurable": {"thread_id": "chat-1"}}

            async with AsyncSqliteSaver.from_conn_string(database_path) as checkpointer:
                agent = create_agent(
                    model=FakeListChatModel(responses=["First reply."]),
                    tools=[],
                    checkpointer=checkpointer,
                )
                await agent.ainvoke(
                    {"messages": [{"role": "user", "content": "First question."}]},
                    config,
                )

            async with AsyncSqliteSaver.from_conn_string(database_path) as checkpointer:
                agent = create_agent(
                    model=FakeListChatModel(responses=[]),
                    tools=[],
                    checkpointer=checkpointer,
                )
                state = await agent.aget_state(config)

            self.assertEqual(len(state.values["messages"]), 2)


if __name__ == "__main__":
    unittest.main()
