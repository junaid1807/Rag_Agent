# Project structure

The application provides a FastAPI service and CLI around a LangGraph-backed
agent, local RAG, MCP tools, and persistent SQLite memory. The package layout
groups the currently implemented components:

- `app/main.py` provides the FastAPI application, lifecycle, CLI, and persistent
  conversation setup.
- `app/api/` contains the health, chat, approval, and dependency routes.
- `app/services/chat_service.py` invokes the agent and resumes approved tool calls.
- `app/agents/graph.py` constructs the agent graph and system prompt.
- `app/llm/` and `app/middleware/` contain model and agent middleware code.
- `app/rag/` contains document ingestion; the persisted FAISS index remains in
  the root `storage/` directory.
- `app/tools/mcp/` contains the MCP client and server.
- `app/memory/` contains persistent semantic and episodic memory.
- `evaluation/` contains the evaluator and its JSONL dataset.

Run the API with `uvicorn app.main:app`; run the package CLI with `python -m app.main`,
`python -m app.rag.ingestion`, and `python -m evaluation.evaluate`.

The API currently has no authentication. PostgreSQL, Redis, and deployment
automation are not implemented yet.
