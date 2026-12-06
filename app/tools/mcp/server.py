from __future__ import annotations

from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from mcp.server.fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_DIR = PROJECT_ROOT / "storage"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RESULT_LIMIT = 5

mcp = FastMCP("rag-research-tools")
_RAG_INDEX: VectorStoreIndex | None = None


def _validate_query(query: str) -> str:
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("Query must not be empty.")
    return normalized_query


def _load_index() -> VectorStoreIndex:
    if not STORAGE_DIR.is_dir():
        raise FileNotFoundError(f"RAG storage directory not found: {STORAGE_DIR}")

    vector_store = FaissVectorStore.from_persist_dir(str(STORAGE_DIR))
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=str(STORAGE_DIR),
    )
    embedding_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    return load_index_from_storage(
        storage_context,
        embed_model=embedding_model,
    )


def _retrieve_passages(query: str) -> str:
    index = _RAG_INDEX
    if index is None:
        raise RuntimeError("The local RAG index has not been initialized.")

    nodes = index.as_retriever(similarity_top_k=RESULT_LIMIT).retrieve(query)
    if not nodes:
        return "No relevant documents were found in the local knowledge base."

    passages = []
    for position, node in enumerate(nodes, start=1):
        score = f"{node.score:.4f}" if node.score is not None else "N/A"
        source = node.metadata.get("source", "unknown")
        passages.append(
            f"[Passage {position} | Score: {score} | Source: {source}]\n"
            f"{node.get_content().strip()}"
        )
    return "\n\n".join(passages)


@mcp.tool()
async def rag_knowledge_base(query: str) -> str:
    """Search the local FAISS knowledge base for relevant document passages."""
    normalized_query = _validate_query(query)
    return _retrieve_passages(normalized_query)


@mcp.tool()
def web_search(query: str) -> str:
    """Search DuckDuckGo for current web pages relevant to a query."""
    normalized_query = _validate_query(query)

    from ddgs import DDGS

    results = DDGS().text(normalized_query, max_results=RESULT_LIMIT)
    if not results:
        return "DuckDuckGo returned no results."

    return "\n\n".join(
        f"{result.get('title', 'Untitled')}\n"
        f"{result.get('body', '')}\n"
        f"{result.get('href', '')}"
        for result in results
    )


@mcp.tool()
def arxiv_search(query: str) -> str:
    """Search ArXiv for recent academic papers matching a query."""
    normalized_query = _validate_query(query)

    import arxiv

    client = arxiv.Client(page_size=RESULT_LIMIT, delay_seconds=3, num_retries=2)
    search = arxiv.Search(
        query=normalized_query,
        max_results=RESULT_LIMIT,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    results = list(client.results(search))
    if not results:
        return "ArXiv returned no matching papers."

    return "\n\n---\n\n".join(
        f"{paper.title}\n"
        f"Authors: {', '.join(author.name for author in paper.authors[:3])}\n"
        f"Published: {paper.published.date()}\n"
        f"Abstract: {paper.summary[:700]}\n"
        f"URL: {paper.entry_id}"
        for paper in results
    )


@mcp.tool()
def wikipedia_search(query: str) -> str:
    """Find a relevant Wikipedia article and return its summary and URL."""
    normalized_query = _validate_query(query)

    import wikipedia
    from wikipedia.exceptions import DisambiguationError, PageError

    titles = wikipedia.search(normalized_query, results=3)
    if not titles:
        return "Wikipedia returned no matching articles."

    pages = []
    for title in titles:
        try:
            page = wikipedia.page(title, auto_suggest=False)
        except DisambiguationError as error:
            alternatives = ", ".join(error.options[:5])
            pages.append(f"{title} is ambiguous. Possible pages: {alternatives}")
            continue
        except PageError:
            continue

        pages.append(f"{page.title}\n{page.summary[:2000]}\nURL: {page.url}")

    return "\n\n---\n\n".join(pages) or "No accessible Wikipedia articles were found."


def main() -> None:
    global _RAG_INDEX
    _RAG_INDEX = _load_index()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
