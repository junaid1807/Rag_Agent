"""Add documents to the local FAISS index used by the RAG knowledge base.

Usage:
    python -m app.rag.ingestion docs/
    python -m app.rag.ingestion report.pdf notes.md
    python -m app.rag.ingestion docs/ --rebuild

Restart the agent afterwards; the MCP server loads the index at startup.
"""

import argparse
import sys
from pathlib import Path

import faiss
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STORAGE_DIR = PROJECT_ROOT / "storage"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


def _metadata(path: str) -> dict[str, str]:
    return {"source": Path(path).name}


def load_documents(paths: list[str]) -> list[Document]:
    documents = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            sys.exit(f"Path not found: {path}")

        if path.is_dir():
            reader = SimpleDirectoryReader(
                input_dir=str(path),
                recursive=True,
                filename_as_id=True,
                file_metadata=_metadata,
            )
        else:
            reader = SimpleDirectoryReader(
                input_files=[str(path)],
                filename_as_id=True,
                file_metadata=_metadata,
            )
        documents.extend(reader.load_data())

    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Add documents to the RAG index.")
    parser.add_argument("paths", nargs="+", help="Files or folders to ingest.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete existing index files first (database-backed memory is unaffected).",
    )
    args = parser.parse_args()

    documents = load_documents(args.paths)
    if not documents:
        sys.exit("No readable documents found.")

    embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    if args.rebuild:
        for file in STORAGE_DIR.glob("*.json"):
            file.unlink()

    if not args.rebuild and (STORAGE_DIR / "docstore.json").exists():
        vector_store = FaissVectorStore.from_persist_dir(str(STORAGE_DIR))
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=str(STORAGE_DIR),
        )
        index = load_index_from_storage(storage_context, embed_model=embed_model)

        known_doc_ids = set(index.ref_doc_info)
        new_documents = []
        seen_doc_ids = set(known_doc_ids)
        for document in documents:
            if document.doc_id not in seen_doc_ids:
                new_documents.append(document)
                seen_doc_ids.add(document.doc_id)

        skipped = len(documents) - len(new_documents)
        for document in new_documents:
            index.insert(document)
        print(f"Added {len(new_documents)} new, skipped {skipped} already indexed.")
        if skipped:
            print("Edited a file? FAISS can't delete vectors; use --rebuild.")
    else:
        vector_store = FaissVectorStore(
            faiss_index=faiss.IndexFlatL2(EMBEDDING_DIMENSIONS)
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=embed_model,
        )
        print(f"Built new index from {len(documents)} document(s).")

    index.storage_context.persist(persist_dir=str(STORAGE_DIR))
    print(f"Saved to {STORAGE_DIR}")


if __name__ == "__main__":
    main()
