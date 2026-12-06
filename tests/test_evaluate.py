import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.evaluate import (
    load_evaluation_cases,
    retrieve_contexts,
    write_evaluation_output,
)


class EvaluationDatasetTests(unittest.TestCase):
    def test_load_evaluation_cases_reads_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                '{"question":"What is RAG?","reference":"Retrieval-augmented generation"}\n',
                encoding="utf-8",
            )

            cases = load_evaluation_cases(path)

        self.assertEqual(
            cases,
            [
                {
                    "question": "What is RAG?",
                    "reference": "Retrieval-augmented generation",
                }
            ],
        )

    def test_load_evaluation_cases_rejects_missing_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                '{"question":"What is RAG?"}\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "reference"):
                load_evaluation_cases(path)

    def test_retrieve_contexts_uses_retriever_top_k(self):
        class Node:
            def __init__(self, content):
                self.content = content

            def get_content(self):
                return self.content

        class Retriever:
            def retrieve(self, question):
                self.question = question
                return [Node("first"), Node("second")]

        class Index:
            def __init__(self):
                self.retriever = Retriever()

            def as_retriever(self, similarity_top_k):
                self.top_k = similarity_top_k
                return self.retriever

        index = Index()

        contexts = retrieve_contexts(index, "What is RAG?", top_k=2)

        self.assertEqual(contexts, ["first", "second"])
        self.assertEqual(index.top_k, 2)
        self.assertEqual(index.retriever.question, "What is RAG?")

    def test_write_evaluation_output_creates_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "report.json"
            path = write_evaluation_output(
                output,
                {"metrics": {"faithfulness": 0.75}},
            )
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["metrics"]["faithfulness"], 0.75)


if __name__ == "__main__":
    unittest.main()
