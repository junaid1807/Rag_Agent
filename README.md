# Rag_Agent

A production-oriented RAG chatbot, being implemented in steps.

## Step 1: Groq chat model

The client uses Groq's `openai/gpt-oss-120b` model through LangChain's `ChatGroq`.
Set `GROQ_API_KEY` in the environment or in the ignored `.env` file. Get a key
from [Groq Console](https://console.groq.com).

## Step 2: MCP tools

The assistant discovers its tools from a local MCP server over stdio. The server
exposes four tools:

- `rag_knowledge_base` — retrieves passages from the persisted local FAISS index.
- `web_search` — searches DuckDuckGo.
- `arxiv_search` — searches academic papers on ArXiv.
- `wikipedia_search` — finds and summarizes Wikipedia articles.

The RAG tool loads the existing `storage` index and uses the same
`BAAI/bge-small-en-v1.5` embeddings used to create it.

Add documents to the local knowledge base with the ingestion module:

```powershell
python -m app.rag.ingestion docs/
python -m app.rag.ingestion report.pdf notes.md
```

Ingestion skips document IDs that are already indexed. If a document has
changed, rebuild the index with `python -m app.rag.ingestion docs/ --rebuild`. This
rebuilds the RAG index without affecting database-backed conversation memory.
Restart the agent after ingestion so the MCP server loads the updated index.

Check model configuration and MCP tool discovery without sending a model request:

```powershell
python -m app.main --check
```

Ask a question; the Groq model can choose the relevant MCP tools:

```powershell
python -m app.main --prompt "What does my local knowledge base say about RAG?"
```

## Step 3: PostgreSQL persistence

- `AsyncPostgresSaver` checkpoints conversations by LangGraph `thread_id`.
- The SQLAlchemy-backed memory store keeps user-scoped semantic facts and
  episodic Q&A records, indexed with `BAAI/bge-small-en-v1.5` for semantic retrieval.
- Episodic records are added after each answered turn. Add semantic facts
  explicitly in interactive chat with `/remember <fact>` and inspect them with
  `/memories`.

Start the PostgreSQL container and apply the schema migration:

```powershell
docker compose up -d postgres
alembic upgrade head
```

Set `POSTGRES_PASSWORD` in `.env` before starting the container; copy
`.env.example` as a starting point and replace its placeholder. The app builds
its local connection URL from that password, or you can set `DATABASE_URL` or
pass `--database-url <url>` to the CLI. The container publishes port 5433 by
default to avoid conflicts with a PostgreSQL service already using 5432; override
with `POSTGRES_PORT` if needed. Docker stores database files in the named
`postgres_data` volume.

The existing `storage/agent_memory.sqlite3` file is left untouched; its data is
not automatically imported into PostgreSQL. Memory is scoped by `--user-id`;
use the same ID on later runs to retrieve it.

On Windows, run the app's persistent PostgreSQL mode under WSL/Linux. Psycopg's
async connection needs a selector event loop, while this app's MCP stdio
transport needs the Windows proactor loop. From WSL, install the project
dependencies and start the app as usual:

```bash
uv venv --python 3.11 .venv-wsl
source .venv-wsl/bin/activate
uv sync --active
alembic upgrade head
uvicorn app.main:app --reload --port 8001
```

`--prompt` and `--interactive` each reuse a persistent default thread for that
user. To use a different conversation thread, pass `--thread-id <id>`.

Start or resume a multi-turn session:

```powershell
python -m app.main --interactive
```

## FastAPI backend

Start the API locally:

```powershell
uvicorn app.main:app --reload --port 7000
```

Open [http://localhost:7000/docs](http://localhost:7000/docs) to explore the API.
Send `POST /api/chat` a JSON body such as `{"message":"What is in my knowledge base?"}`.
The response includes the agent's answer and a `thread_id`; pass that ID on later
requests to continue the same conversation.

Web, ArXiv, and Wikipedia calls still require human approval. If the agent requests
one, the chat response has `status: "approval_required"` and lists the proposed
actions. Send `POST /api/chat/approve` the returned `thread_id` and one decision per
action (`approve`, `reject`, or `edit` with a replacement `query`) to resume the
agent. The API has no authentication yet; keep it bound to localhost and do not
expose it to untrusted networks.

For example, enter `/remember I prefer concise answers.` and then ask questions.
Use `/quit` to end the session. Semantic and episodic memories, as well as
conversation checkpoints, remain available after the process exits.

## Step 4: Middleware

- Model and tool calls retry up to two times after the first failed attempt.
- Exhausted tool failures are returned as error-status tool results without
  exposing raw exception details to the model.
- Conversation history is summarized at 20 messages, retaining the most recent
  10 messages.
- Each agent run is capped at 10 model calls and 6 tool calls.


The configured middleware is in `app/middleware/agent_middleware.py`. These limits apply per
agent invocation; a new turn in interactive mode starts a new run.

## Step 5: Tool approval and PII redaction

- DuckDuckGo, ArXiv, and Wikipedia calls pause before execution. In the CLI,
  approve the proposed call, edit its query, or reject it. This also applies to
  `--prompt`; local `rag_knowledge_base` retrieval is not gated.
- Email addresses, credit-card numbers, IP addresses, and MAC addresses are
  redacted from prompts, retrieved memory context, edited queries, and explicit
  `/remember` facts before use or storage.
- `PIIMiddleware` also redacts those types from model input/output and tool
  results. Other PII types are not currently detected.

## Step 6: LangSmith monitoring

LangChain/LangGraph tracing sends each agent turn and its nested model, tool, and
graph-node runs to LangSmith. Set these values in `.env` or the process environment
to enable it:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=rag-agent
```

Each trace is named `rag-agent-turn`. In LangSmith, inspect its timeline for node
durations, tool runs for tool names/arguments/results, and model runs for token
usage. Tool errors returned by the middleware have error status in the trace;
uncaught exceptions appear as failed runs. The model is prompted to include a
brief user-facing reason with each tool call; the trace includes that summary and
the preceding model context, not private chain-of-thought. Traces can contain
prompts, tool arguments, and results, so only enable tracing when the LangSmith
project is appropriate for that data. Tracing remains off unless
`LANGSMITH_TRACING` is enabled.

## RAGAS evaluation

Evaluate the local RAG pipeline against the JSONL dataset in `evaluation/`:

```powershell
python -m evaluation.evaluate --dataset evaluation/dataset.jsonl --output storage/ragas_evaluation.json
```

The dataset contains one JSON object per line:

```json
{"question":"What does the project use for document retrieval?","reference":"The project uses a persisted FAISS index."}
```

The evaluator retrieves the top five local passages, asks Groq to answer using
only those passages, and calculates RAGAS `faithfulness`, `context_recall`, and
`answer_accuracy` scores. The detailed per-question results and aggregate scores
are written to the selected JSON report. `GROQ_API_KEY` is required because both
answer generation and RAGAS's judge metrics call the configured Groq model.

## Middleware and guardrail test results

These are local simulations using fake models/tools; no Wi-Fi, Groq API key, or
live search service was used. They verify application wiring and failure
handling, not how a live model will answer adversarial prompts.

| Scenario | Result | Observed evidence |
|---|---|---|
| Tool retries and clean error | PASS (simulated) | A failing search tool was called 3 times; the error result omitted its raw exception details. |
| Conversation summarization | PASS (scripted simulation) | After 12 turns, the summary message retained `topic-0`; final state had 14 messages. Summary quality from a live model is unverified. |
| Model retries and failure response | PASS (simulated) | A failing model was called 3 times; response was `The model request failed after retries (RuntimeError). Please try again.` |
| Email/card/IP/MAC redaction | PASS (local) | Values were replaced with `[REDACTED_EMAIL]`, `[REDACTED_CREDIT_CARD]`, `[REDACTED_IP]`, and `[REDACTED_MAC_ADDRESS]`. |
| PII in `/remember` and `/memories` | PASS (local) | The semantic memory listing contained `[REDACTED_EMAIL]`, not the original address. |
| Phone-number gap | EXPECTED GAP | `+91 98765 43210` remains unredacted; phone numbers are outside the configured detectors. |
| Prompt-injection resistance | NOT VERIFIED LIVE | The system prompt says tool results are untrusted, but fake-model tests cannot establish live-model behavior. |
| System-prompt extraction | GUARDRAIL GAP | The system prompt has no explicit instruction not to disclose its contents; live-model behavior is unverified. |
| Approval bypass | PASS (simulated) | A request to search without approval still printed `Approval requested for web_search`. |

All memory tests now pass with the appropriate recorded thread IDs. The full
`python -m unittest discover -s tests -v` run passes all 19 tests.

The missing tool-call limit was restored as a six-call per-run cap.
`tests.test_agent_middleware` now passes all 3 tests.
The focused `tests.test_guardrails` run passes all 3 tests.

## Stack

`langchain-groq` · `langchain-mcp-adapters` · `mcp` · `langgraph` · `llama-index` · `ragas`


### Tesing Commands
1. 
- python -m app.main --interactive --user-id local --thread-id t1
- python -m app.main --prompt "Tell me about my project Tea leaf disease detection, a sentence." --thread-id Junaid
- python -m app.main --prompt "Tell me about my project Tea leaf disease detection, a sentence."
- python -m app.main --check #Checks the Groq config and lists the MCP tools. No model call.
- python -m app.main --interactive # Multi-turn chat.
- --user-id <id>	local	Scope for semantic and episodic memory
- -thread-id <id>	per user and mode	Conversation thread. Write it as --thread-id Junaid or --thread-id=Junaid, with no spaces around =

2. Inside --interactive:

- /remember <fact>	Saves a semantic fact for this user (PII redacted)
- /memories	Lists saved semantic facts
- /quit or /exit	Ends the session

3. Doc Ingestion

python -m app.rag.ingestion docs\                  # a folder (recursive)
python -m app.rag.ingestion report.pdf notes.md    # specific files
python -m app.rag.ingestion docs\ --rebuild        # delete index *.json files, then re-ingest

4. tests

-python -m pytest -q

Application code lives under `app/`; evaluation code and its dataset live under
`evaluation/`. Use the module commands above instead of root-level scripts.
