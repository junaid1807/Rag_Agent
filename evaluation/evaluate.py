import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from app.llm.client import MODEL_NAME, create_chat_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = PROJECT_ROOT / "storage"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DATASET = Path(__file__).resolve().parent / "dataset.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "storage" / "ragas_evaluation.json"


def load_evaluation_cases(path: str | Path) -> list[dict[str, str]]:
    dataset_path = Path(path).expanduser().resolve()
    cases: list[dict[str, str]] = []

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {dataset_path} at line {line_number}: {exc}"
                ) from exc

            if not isinstance(case, dict):
                raise ValueError(
                    f"Evaluation case at line {line_number} must be a JSON object."
                )
            question = str(case.get("question", "")).strip()
            reference = str(case.get("reference", "")).strip()
            if not question:
                raise ValueError(
                    f"Evaluation case at line {line_number} must include 'question'."
                )
            if not reference:
                raise ValueError(
                    f"Evaluation case at line {line_number} must include 'reference'."
                )
            cases.append({"question": question, "reference": reference})

    if not cases:
        raise ValueError(f"Evaluation dataset is empty: {dataset_path}")
    return cases


def load_rag_index() -> VectorStoreIndex:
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


def retrieve_contexts(index: VectorStoreIndex, question: str, top_k: int = 5) -> list[str]:
    nodes = index.as_retriever(similarity_top_k=top_k).retrieve(question)
    return [node.get_content().strip() for node in nodes if node.get_content().strip()]


async def answer_from_context(model: Any, question: str, contexts: list[str]) -> str:
    context_text = "\n\n".join(
        f"[Context {position}] {context}"
        for position, context in enumerate(contexts, start=1)
    )
    prompt = (
        "Answer the question using only the supplied context. "
        "If the context does not contain enough information, say that it cannot be answered.\n\n"
        f"Context:\n{context_text or 'No relevant context found.'}\n\n"
        f"Question:\n{question}"
    )
    for attempt in range(6):
        try:
            response = await model.ainvoke([HumanMessage(content=prompt)])
            return str(response.content).strip()
        except Exception as exc:  # Groq free tier raises 429 rate-limit errors
            if attempt == 5 or not any(k in str(exc).lower() for k in ("429", "rate")):
                raise
            wait = 15 * (attempt + 1)
            print(f"Rate limited, retrying in {wait}s...")
            await asyncio.sleep(wait)


async def build_evaluation_dataset(
    cases: list[dict[str, str]],
    top_k: int = 3,
    delay: float = 10.0,
) -> list[dict[str, Any]]:
    model = create_chat_model()
    index = load_rag_index()
    rows: list[dict[str, Any]] = []

    for position, case in enumerate(cases):
        if position:
            await asyncio.sleep(delay)
        contexts = retrieve_contexts(index, case["question"], top_k=top_k)
        response = await answer_from_context(model, case["question"], contexts)
        rows.append(
            {
                "user_input": case["question"],
                "retrieved_contexts": contexts,
                "response": response,
                "reference": case["reference"],
            }
        )
    return rows


def run_ragas_evaluation(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    from ragas import EvaluationDataset, evaluate
    from ragas.run_config import RunConfig
    from ragas.metrics import ContextRecall, FactualCorrectness, Faithfulness

    dataset = EvaluationDataset.from_list(rows)
    model = create_chat_model()
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(llm=model),
            ContextRecall(llm=model),
            FactualCorrectness(llm=model),
        ],
        llm=model,
        # One call at a time, with long retries, to stay inside free-tier limits.
        run_config=RunConfig(max_workers=1, max_retries=10, max_wait=60, timeout=300),
        raise_exceptions=False,
        show_progress=True,
    )

    scores = result.to_pandas().to_dict(orient="records")
    # Replace NaN with None: NaN breaks averages and is not valid JSON.
    for row in scores:
        for name, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                row[name] = None
                print(f"WARNING: no {name} score for: {row.get('user_input')}")

    aggregate: dict[str, float] = {}
    for name in {key for row in scores for key in row}:
        values = [
            row[name] for row in scores if isinstance(row.get(name), (int, float))
        ]
        if values:
            aggregate[name] = sum(values) / len(values)

    return {
        "model": MODEL_NAME,
        "metrics": aggregate,
        "rows": scores,
    }


def write_evaluation_output(
    path: str | Path,
    payload: dict[str, Any],
) -> Path:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the local RAG pipeline with RAGAS."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"JSONL dataset (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"JSON report path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of local RAG contexts to retrieve (default: 3).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N dataset questions.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=10.0,
        help="Seconds to wait between answer-generation calls (default: 10).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")

    cases = load_evaluation_cases(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    rows = asyncio.run(
        build_evaluation_dataset(cases, top_k=args.top_k, delay=args.delay)
    )
    payload = run_ragas_evaluation(rows)
    output_path = write_evaluation_output(args.output, payload)

    print("RAGAS evaluation complete")
    for name, score in payload["metrics"].items():
        print(f"{name}: {score:.4f}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()