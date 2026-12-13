# Rag_Agent

[![Tests](https://github.com/junaid1807/Rag_Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/junaid1807/Rag_Agent/actions/workflows/tests.yml)

A production-oriented agentic RAG assistant. A LangGraph agent powered by Groq
(`openai/gpt-oss-120b`) answers questions using a local FAISS knowledge base,
web search, ArXiv and Wikipedia. Tools are served over the Model Context Protocol
(MCP), conversations and long-term memory persist in PostgreSQL, and external
tool calls require human approval.

## Features

- **Agentic tool use.** The model chooses among four MCP tools: local RAG, DuckDuckGo, ArXiv and Wikipedia.
- **Local knowledge base.** LlamaIndex and a persisted FAISS index with `BAAI/bge-small-en-v1.5` embeddings.
- **Persistent memory.** LangGraph checkpoints per conversation thread, plus user-scoped semantic facts and episodic Q&A records, all in PostgreSQL.
- **Human-in-the-loop.** Web, ArXiv and Wikipedia calls pause for approval, in both the CLI and the REST API. Each action can be approved, edited or rejected.
- **PII redaction.** Emails, credit-card numbers, IP addresses and MAC addresses are redacted before use or storage.
- **Resilience.** Retries, per-run call limits and conversation summarization are applied through middleware.
- **Observability.** Optional LangSmith tracing of every agent turn.
- **Evaluation.** A RAGAS harness scores faithfulness, context recall and answer accuracy.
- **Two interfaces.** A CLI (single prompt or interactive) and a FastAPI backend.

## Architecture

```mermaid
flowchart LR
    Client["FastAPI API or CLI"] --> Agent["LangGraph agent<br/>retries, limits, summarization,<br/>PII redaction, approval"]
    Agent --> LLM["Groq<br/>gpt-oss-120b"]
    Agent --> MCP["Local MCP server (stdio)"]
    MCP --> RAG["rag_knowledge_base<br/>FAISS index"]
    MCP --> Ext["web_search, arxiv_search,<br/>wikipedia_search"]
    Agent --> PG[("PostgreSQL<br/>checkpoints and memory")]
```

```text
app/
  agents/       LangGraph agent construction
  api/          FastAPI routes and dependencies
  db/           SQLAlchemy models, database config, PostgreSQL memory store
  llm/          Groq chat model client
  memory/       Semantic and episodic long-term memory
  middleware/   Retries, limits, summarization, PII redaction, tool approval
  rag/          Document ingestion into the FAISS index
  services/     Chat service shared by the API
  tools/mcp/    MCP server (the four tools) and client
evaluation/     RAGAS evaluation and dataset
migrations/     Alembic migrations
storage/        Persisted FAISS index
tests/          Unit and integration tests
docs/           Design notes and sample documents
```

## Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- Docker (for PostgreSQL)
- A [Groq API key](https://console.groq.com/)
- Linux, macOS or WSL. On native Windows, persistent PostgreSQL mode is not supported (see [Windows](#windows-wsl)).

## Quick start

```bash
# 1. Install dependencies
uv sync

# 2. Configure the environment
#    create .env and set GROQ_API_KEY and POSTGRES_PASSWORD (see Configuration)

# 3. Start PostgreSQL and apply the schema
docker compose up -d postgres
alembic upgrade head

# 4. Add documents to the knowledge base
python -m app.rag.ingestion docs/

# 5. Verify configuration and tool discovery (no model call)
python -m app.main --check

# 6. Ask a question
python -m app.main --prompt "What does my local knowledge base say about RAG?"
```

### Windows (WSL)

Psycopg's async connection needs a selector event loop, while the MCP stdio
transport needs the Windows proactor loop, so run the persistent mode under WSL:

```bash
uv venv --python 3.11 .venv-wsl
source .venv-wsl/bin/activate
uv sync --active
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

## Configuration

Set these in `.env` (git-ignored) or in the process environment.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | | Groq model access |
| `RAG_AGENT_API_KEYS` | Yes for the REST API | | Comma-separated `user_id:key` pairs used to authenticate API requests |
| `POSTGRES_PASSWORD` | Yes, unless `DATABASE_URL` is set | | Password for the local PostgreSQL container and connection |
| `DATABASE_URL` | No | built from the values below | Full SQLAlchemy URL; overrides the individual settings |
| `POSTGRES_USER` | No | `rag_agent` | Database user |
| `POSTGRES_DB` | No | `rag_agent` | Database name |
| `POSTGRES_HOST` | No | `localhost` | Database host |
| `POSTGRES_PORT` | No | `5433` | Published port, chosen to avoid clashing with a local PostgreSQL on 5432 |
| `LANGSMITH_TRACING` | No | off | Set to `true` to enable tracing |
| `LANGSMITH_API_KEY` | With tracing | | LangSmith key |
| `LANGSMITH_PROJECT` | No | | LangSmith project name |
| `FRONTEND_ORIGINS` | No | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins allowed by the REST API |

Database files live in the named Docker volume `postgres_data`.

## Usage

### Knowledge base ingestion

```bash
python -m app.rag.ingestion docs/                  # a folder (recursive)
python -m app.rag.ingestion report.pdf notes.md    # specific files
python -m app.rag.ingestion docs/ --rebuild        # delete index JSON files, then re-ingest
```

- Document IDs that are already indexed are skipped. If a document changed, re-ingest with `--rebuild`.
- `--rebuild` affects only the RAG index, never conversation memory in PostgreSQL.
- Restart the agent after ingestion so the MCP server loads the updated index.

### Command-line interface

| Command | Description |
| --- | --- |
| `python -m app.main --check` | Validate model configuration and list MCP tools, with no model call |
| `python -m app.main --prompt "..."` | Ask a single question |
| `python -m app.main --interactive` | Start or resume a multi-turn session |

| Option | Description |
| --- | --- |
| `--user-id <id>` | Scope for semantic and episodic memory. Use the same ID to retrieve it later (example: `local`) |
| `--thread-id <id>` | Conversation thread. Without it, `--prompt` and `--interactive` each reuse a persistent default thread for that user |
| `--database-url <url>` | Override the database connection |

Commands inside `--interactive`:

| Command | Description |
| --- | --- |
| `/remember <fact>` | Save a semantic fact for this user (PII is redacted first) |
| `/memories` | List saved semantic facts |
| `/quit`, `/exit` | End the session |

```bash
python -m app.main --interactive --user-id local --thread-id t1
```

Episodic records are added automatically after each answered turn. Semantic facts,
episodic records and checkpoints all survive process restarts.

### REST API

```bash
uvicorn app.main:app --reload --port 8001
```

Interactive docs are at `http://localhost:8001/docs`.

### React frontend

The React/Vite client lives in `frontend/`. Start the API, then run:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` requests to
`http://localhost:8001`; override `VITE_API_BASE_URL` when deploying. Enter an
API key in the connection dialog to use the current API-key authentication. The
key is not in the frontend bundle or saved to browser storage, but it is
available to the browser and this direct API-key flow is for local development
only. Production needs Google OIDC or a server-side session/BFF; neither is
implemented yet. Configure trusted origins with `FRONTEND_ORIGINS` and do not
expose the API to untrusted networks.

Conversation labels, thread IDs and displayed message history are stored in the
browser's local storage. The API currently provides no conversation-list or
history endpoint, so this local list is what lets the client switch between
threads. Retrieved source citations and completed tool traces are also not
returned by the current API; only pending approval actions can be displayed.

### Swagger Demo

![FastAPI Swagger UI walkthrough](./Screen%20Recording%20-%20Dec%2010%2C%202026.gif)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness check |
| `POST` | `/api/chat` | Send a message; returns an answer or a pending approval |
| `POST` | `/api/chat/approve` | Resolve pending tool approvals and resume the agent |

**Chat**

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-with-your-user-api-key" \
  -d '{"message": "What is in my knowledge base?"}'
```

Configure `RAG_AGENT_API_KEYS` as comma-separated `user_id:key` pairs in `.env`.
The API identifies each user from the supplied key; use the same key on later
requests to continue that user's conversations.

**Approval flow.** Web, ArXiv and Wikipedia calls require approval. When the agent
requests one, the response has `status: "approval_required"` and lists the proposed actions:

```json
{
  "status": "approval_required",
  "thread_id": "abc123",
  "actions": [{ "tool": "web_search", "arguments": { "query": "RAG deployment" } }]
}
```

Resume with one decision per action (`approve`, `reject`, or `edit` with a replacement query):

```bash
curl -X POST http://localhost:8000/api/chat/approve \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-with-your-user-api-key" \
  -d '{"thread_id": "abc123", "decisions": [{"type": "approve"}]}'
```

A completed turn returns `{"status": "completed", "thread_id": "...", "answer": "..."}`.

> **Security.** Chat routes require the `X-API-Key` header. Keep the API bound to
> localhost and do not expose it to untrusted networks.

## Safety and reliability

**Middleware** (`app/middleware/agent_middleware.py`), applied per agent run:

- Model and tool calls retry up to two times after the first failed attempt.
- Exhausted tool failures are returned as error-status tool results without exposing raw exception details to the model.
- A run is capped at 10 model calls and 6 tool calls. A new turn in interactive mode starts a new run.
- Long conversation history is summarized, keeping the most recent messages.

**Tool approval.** `web_search`, `arxiv_search` and `wikipedia_search` pause before execution. In the CLI you can approve, edit the query, or reject; this also applies to `--prompt`. Local `rag_knowledge_base` retrieval is not gated.

**PII redaction.** Emails, credit-card numbers, IP addresses and MAC addresses are redacted from prompts, retrieved memory context, edited queries and `/remember` facts before use or storage. `PIIMiddleware` also redacts these types from model input and output and from tool results.

### Verification and known gaps

The results below come from local simulations with fake models and tools. No Groq key,
network or live search service was used. They verify application wiring and failure
handling, not how a live model answers adversarial prompts.

| Scenario | Status | Evidence |
| --- | --- | --- |
| Tool retries and clean error | Pass (simulated) | A failing tool was called 3 times; the error result omitted the raw exception |
| Conversation summarization | Pass (scripted) | After 12 turns the summary retained the early topic; summary quality from a live model is unverified |
| Model retries and failure response | Pass (simulated) | A failing model was called 3 times and returned a clean failure message |
| Email, card, IP, MAC redaction | Pass | Values replaced with `[REDACTED_EMAIL]`, `[REDACTED_CREDIT_CARD]`, `[REDACTED_IP]`, `[REDACTED_MAC_ADDRESS]` |
| PII in `/remember` and `/memories` | Pass | The stored fact contained the placeholder, not the original address |
| Approval bypass | Pass (simulated) | A request to search without approval still triggered the approval prompt |
| Phone numbers | Known gap | Not covered by the configured detectors, so they remain unredacted |
| Prompt-injection resistance | Not verified live | The system prompt marks tool results as untrusted; live-model behavior is untested |
| System-prompt disclosure | Known gap | The system prompt has no explicit instruction against revealing itself |

## Observability (LangSmith)

Tracing is off unless `LANGSMITH_TRACING` is enabled:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=rag-agent
```

Each agent turn is traced as `rag-agent-turn`, with its nested model, tool and graph-node runs.
Use the timeline for node durations, tool runs for names, arguments and results, and model runs
for token usage. Tool errors returned by the middleware show an error status, and uncaught
exceptions appear as failed runs. The model is prompted to give a brief user-facing reason with
each tool call; traces include that summary but not private chain-of-thought.

Traces can contain prompts, tool arguments and results, so enable tracing only for a LangSmith
project that is appropriate for that data.

## Evaluation (RAGAS)

Evaluate the local RAG pipeline against a JSONL dataset:

```bash
python -m evaluation.evaluate --dataset evaluation/dataset.jsonl --output storage/ragas_evaluation.json
```

Each line is one JSON object:

```json
{"question": "What does the project use for document retrieval?", "reference": "The project uses a persisted FAISS index."}
```

The evaluator retrieves the top five local passages, asks Groq to answer using only those
passages, and computes RAGAS `faithfulness`, `context_recall` and `answer_accuracy`. Per-question
results and aggregate scores are written to the output JSON file. `GROQ_API_KEY` is required,
because both answer generation and RAGAS's judge metrics call the configured Groq model.

## Testing

```bash
python -m pytest -q
```

The suite uses fake models and tools, so it needs no Groq key or live services. One integration
test starts the real MCP server, which loads the embedding model (downloaded on first use).
Tests run automatically on every push and pull request through GitHub Actions
(`.github/workflows/tests.yml`).

## Migration note

The previous SQLite memory file `storage/agent_memory.sqlite3` is left untouched. Its data is
not automatically imported into PostgreSQL.

## Tech stack

LangChain · LangGraph · langchain-groq · MCP (`mcp`, `langchain-mcp-adapters`) · LlamaIndex ·
FAISS · SentenceTransformers (BGE) · FastAPI · PostgreSQL · SQLAlchemy · Alembic · RAGAS · LangSmith

---

*Wait till I make it into production as an app.*
