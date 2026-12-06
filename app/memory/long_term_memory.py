import asyncio
import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import Op, PutOp, Result
from langgraph.store.memory import InMemoryStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
MEMORY_RESULTS_LIMIT = 3


class LocalBgeEmbeddings(Embeddings):
    def __init__(self) -> None:
        self._model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.get_text_embedding_batch(texts, show_progress=False)

    def embed_query(self, text: str) -> list[float]:
        return self._model.get_query_embedding(text)


def create_memory_store(
    embeddings: Embeddings | None = None,
) -> InMemoryStore:
    embedder = embeddings
    if embedder is None:
        embedder = LocalBgeEmbeddings()
    return InMemoryStore(
        index={
            "embed": embedder,
            "dims": EMBEDDING_DIMENSIONS,
            "fields": ["text"],
        }
    )


class SQLiteMemoryStore(InMemoryStore):
    def __init__(
        self,
        database_path: str | Path,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        embedder = embeddings if embeddings is not None else LocalBgeEmbeddings()
        super().__init__(
            index={
                "embed": embedder,
                "dims": EMBEDDING_DIMENSIONS,
                "fields": ["text"],
            }
        )

        with closing(sqlite3.connect(self.database_path, timeout=30)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_memory_items (
                        namespace TEXT NOT NULL,
                        item_key TEXT NOT NULL,
                        value_json TEXT NOT NULL,
                        PRIMARY KEY (namespace, item_key)
                    )
                    """
                )
                rows = connection.execute(
                    """
                    SELECT namespace, item_key, value_json
                    FROM agent_memory_items
                    ORDER BY rowid
                    """
                ).fetchall()

        for namespace_json, key, value_json in rows:
            namespace = tuple(json.loads(namespace_json))
            value = json.loads(value_json)
            index = ["text"] if isinstance(value.get("text"), str) else False
            InMemoryStore.batch(
                self,
                [PutOp(namespace, key, value, index=index)],
            )

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        operations = list(ops)
        self._persist_put_operations(operations)
        return super().batch(operations)

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        operations = list(ops)
        await asyncio.to_thread(self._persist_put_operations, operations)
        return await super().abatch(operations)

    def _persist_put_operations(self, ops: Iterable[Op]) -> None:
        put_operations = [operation for operation in ops if isinstance(operation, PutOp)]
        if not put_operations:
            return

        with closing(sqlite3.connect(self.database_path, timeout=30)) as connection:
            with connection:
                for operation in put_operations:
                    namespace_json = json.dumps(operation.namespace)
                    if operation.value is None:
                        connection.execute(
                            """
                            DELETE FROM agent_memory_items
                            WHERE namespace = ? AND item_key = ?
                            """,
                            (namespace_json, operation.key),
                        )
                    else:
                        connection.execute(
                            """
                            INSERT INTO agent_memory_items (namespace, item_key, value_json)
                            VALUES (?, ?, ?)
                            ON CONFLICT(namespace, item_key)
                            DO UPDATE SET value_json = excluded.value_json
                            """,
                            (
                                namespace_json,
                                operation.key,
                                json.dumps(operation.value, ensure_ascii=False),
                            ),
                        )


class AgentMemory:
    def __init__(
        self,
        user_id: str = "local",
        *,
        store: InMemoryStore | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        normalized_user_id = user_id.strip()
        if not normalized_user_id:
            raise ValueError("user_id must not be empty.")

        self.user_id = normalized_user_id
        self.store = store if store is not None else create_memory_store()
        self.checkpointer = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )

    def remember_semantic(self, text: str) -> None:
        normalized_text = text.strip()
        if not normalized_text:
            raise ValueError("Semantic memory must not be empty.")

        self.store.put(
            self._namespace("semantic"),
            uuid4().hex,
            {
                "kind": "semantic",
                "text": normalized_text,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            index=["text"],
        )

    def record_episode(
        self,
        thread_id: str,
        question: str,
        answer: str,
    ) -> None:
        episode_text = (
            f"User asked: {question.strip()}\n"
            f"Assistant answered: {answer.strip()}"
        )
        self.store.put(
            self._namespace("episodic"),
            uuid4().hex,
            {
                "kind": "episodic",
                "text": episode_text,
                "thread_id": thread_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            index=["text"],
        )

    def retrieve_context(self, query: str, thread_id:str) -> str:
        normalized_query = query.strip()
        if not normalized_query:
            return ""

        semantic_items = self.store.search(
            self._namespace("semantic"),
            query=normalized_query,
            limit=MEMORY_RESULTS_LIMIT,
        )
        episodic_items = self.store.search(
            self._namespace("episodic"),
            query=normalized_query,
            limit=MEMORY_RESULTS_LIMIT,
            filter={"thread_id": thread_id},
        )

        sections = []
        if semantic_items:
            facts = "\n".join(
                f"- {item.value['text']}" for item in semantic_items
            )
            sections.append(f"Semantic memories:\n{facts}")
        if episodic_items:
            episodes = "\n".join(
                f"- {item.value['text']}" for item in episodic_items
            )
            sections.append(f"Relevant past episodes:\n{episodes}")
        return "\n\n".join(sections)

    def list_semantic_memories(self) -> list[str]:
        items = self.store.search(self._namespace("semantic"), limit=100)
        return [str(item.value["text"]) for item in items]

    def _namespace(self, category: str) -> tuple[str, str, str]:
        return ("users", self.user_id, category)
