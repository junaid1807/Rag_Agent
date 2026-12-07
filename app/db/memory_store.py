import asyncio
import json
from collections.abc import Iterable
from typing import Any

from langchain_core.embeddings import Embeddings
from langgraph.store.base import Op, PutOp, Result
from langgraph.store.memory import InMemoryStore
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from app.db.models import AgentMemoryItem
from app.memory.long_term_memory import (
    EMBEDDING_DIMENSIONS,
    LocalBgeEmbeddings,
)


class PostgresMemoryStore(InMemoryStore):
    def __init__(
        self,
        engine: Engine,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.engine = engine
        embedder = embeddings if embeddings is not None else LocalBgeEmbeddings()
        super().__init__(
            index={
                "embed": embedder,
                "dims": EMBEDDING_DIMENSIONS,
                "fields": ["text"],
            }
        )
        with Session(engine) as session:
            rows = session.scalars(
                select(AgentMemoryItem).order_by(
                    AgentMemoryItem.namespace,
                    AgentMemoryItem.item_key,
                )
            ).all()

        for row in rows:
            namespace = tuple(json.loads(row.namespace))
            value: dict[str, Any] = row.value_json
            index = ["text"] if isinstance(value.get("text"), str) else False
            InMemoryStore.batch(
                self,
                [PutOp(namespace, row.item_key, value, index=index)],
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

        with Session(self.engine) as session, session.begin():
            for operation in put_operations:
                namespace = json.dumps(operation.namespace)
                if operation.value is None:
                    session.execute(
                        delete(AgentMemoryItem).where(
                            AgentMemoryItem.namespace == namespace,
                            AgentMemoryItem.item_key == operation.key,
                        )
                    )
                else:
                    session.merge(
                        AgentMemoryItem(
                            namespace=namespace,
                            item_key=operation.key,
                            value_json=operation.value,
                        )
                    )
