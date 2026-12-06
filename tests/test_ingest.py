import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.rag import ingestion as ingest


class IngestTests(unittest.TestCase):
    def test_load_documents_recursively_assigns_stable_ids_and_source(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested_directory = root / "nested"
            nested_directory.mkdir()
            document_path = nested_directory / "notes.txt"
            document_path.write_text("A small test document.", encoding="utf-8")

            first_load = ingest.load_documents([str(root)])
            second_load = ingest.load_documents([str(root)])

        self.assertEqual(len(first_load), 1)
        self.assertEqual(first_load[0].doc_id, second_load[0].doc_id)
        self.assertEqual(first_load[0].metadata["source"], "notes.txt")

    def test_incremental_ingestion_skips_known_and_duplicate_document_ids(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            storage = Path(temporary_directory)
            (storage / "docstore.json").touch()
            known_document = SimpleNamespace(doc_id="known")
            new_document = SimpleNamespace(doc_id="new")

            index = Mock()
            index.ref_doc_info = {"known": object()}
            index.storage_context = SimpleNamespace(persist=Mock())
            storage_context = object()

            with (
                patch.object(ingest, "STORAGE_DIR", storage),
                patch.object(
                    ingest,
                    "load_documents",
                    return_value=[known_document, new_document, new_document],
                ),
                patch.object(ingest, "HuggingFaceEmbedding"),
                patch.object(ingest.FaissVectorStore, "from_persist_dir"),
                patch.object(
                    ingest.StorageContext,
                    "from_defaults",
                    return_value=storage_context,
                ),
                patch.object(ingest, "load_index_from_storage", return_value=index),
                patch("sys.argv", ["ingest.py", "docs/"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ingest.main()

        index.insert.assert_called_once_with(new_document)
        index.storage_context.persist.assert_called_once_with(
            persist_dir=str(storage)
        )

    def test_rebuild_removes_index_json_but_preserves_memory_database(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            storage = Path(temporary_directory)
            (storage / "docstore.json").write_text("old index", encoding="utf-8")
            memory_database = storage / "agent_memory.sqlite3"
            memory_database.write_bytes(b"memory")

            document = SimpleNamespace(doc_id="new")
            storage_context = SimpleNamespace(persist=Mock())
            index = SimpleNamespace(storage_context=storage_context)

            with (
                patch.object(ingest, "STORAGE_DIR", storage),
                patch.object(ingest, "load_documents", return_value=[document]),
                patch.object(ingest, "HuggingFaceEmbedding"),
                patch.object(ingest.faiss, "IndexFlatL2"),
                patch.object(ingest, "FaissVectorStore"),
                patch.object(
                    ingest.StorageContext,
                    "from_defaults",
                    return_value=storage_context,
                ),
                patch.object(
                    ingest.VectorStoreIndex,
                    "from_documents",
                    return_value=index,
                ),
                patch("sys.argv", ["ingest.py", "docs/", "--rebuild"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ingest.main()

            self.assertFalse((storage / "docstore.json").exists())
            self.assertTrue(memory_database.exists())
            storage_context.persist.assert_called_once_with(
                persist_dir=str(storage)
            )


if __name__ == "__main__":
    unittest.main()
