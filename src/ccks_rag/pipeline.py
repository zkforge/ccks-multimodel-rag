from __future__ import annotations

from pathlib import Path
from typing import Any

from ccks_rag.config import dump_config
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.postprocess import clean_answer
from ccks_rag.router import route_question


class FakeRetriever:
    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        return [
            {
                "chunk_id": f"fake:{split}:{document}:0000",
                "split": split,
                "document": document,
                "text": f"fake evidence for {question}",
                "score": 1.0,
            }
        ]


class FakeGenerator:
    def __init__(self, answer: str = "fake answer") -> None:
        self.answer = answer

    def generate(self, question: str, evidence: list[dict[str, Any]], route: dict[str, Any]) -> str:
        return self.answer


class PipelineRunner:
    def __init__(
        self,
        config: dict[str, Any],
        retriever: FakeRetriever | None = None,
        generator: FakeGenerator | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever or FakeRetriever()
        self.generator = generator or FakeGenerator()

    def run(
        self,
        input_path: str | Path,
        split: str,
        output_dir: str | Path,
        limit_docs: int | None = None,
    ) -> dict[str, Path]:
        rows = select_rows(read_jsonl(input_path), limit_docs=limit_docs)
        predictions: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

        for row in rows:
            prediction, trace = self.run_one(row, split)
            predictions.append(prediction)
            traces.append(trace)

        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = run_dir / "predictions.jsonl"
        traces_path = run_dir / "traces.jsonl"
        metrics_path = run_dir / "metrics.json"
        config_path = run_dir / "config.yaml"

        write_jsonl(predictions_path, predictions)
        write_jsonl(traces_path, traces)
        write_jsonl(metrics_path, [contract_metrics(predictions, traces)])
        dump_config(self.config, config_path)

        return {
            "predictions": predictions_path,
            "traces": traces_path,
            "metrics": metrics_path,
            "config": config_path,
        }

    def run_one(self, row: dict[str, Any], split: str) -> tuple[dict[str, Any], dict[str, Any]]:
        question = str(row["question"])
        document = str(row["document"])
        route = route_question(question)
        evidence = self.retriever.retrieve(
            question=question,
            split=split,
            document=document,
            top_k=int(route["retrieval_top_k"]),
        )
        raw_answer = self.generator.generate(question, evidence, route)
        final_answer = clean_answer(raw_answer, str(route["type"]))

        prediction = {"id": row["id"], "answer": final_answer}
        trace = {
            "id": row["id"],
            "split": split,
            "document": document,
            "question": question,
            "route": route["type"],
            "raw_answer": raw_answer,
            "final_answer": final_answer,
            "retry_count": 0,
            "retrieved_chunk_ids": [item["chunk_id"] for item in evidence],
        }
        return prediction, trace


def build_fake_runner(config: dict[str, Any]) -> PipelineRunner:
    return PipelineRunner(config=config, retriever=FakeRetriever(), generator=FakeGenerator())


def select_rows(rows: list[dict[str, Any]], limit_docs: int | None = None) -> list[dict[str, Any]]:
    if not limit_docs:
        return rows
    documents: list[str] = []
    for row in rows:
        document = str(row["document"])
        if document not in documents:
            documents.append(document)
        if len(documents) >= limit_docs:
            break
    allowed_documents = set(documents)
    return [row for row in rows if row["document"] in allowed_documents]


def contract_metrics(predictions: list[dict[str, Any]], traces: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pred_count": len(predictions),
        "trace_count": len(traces),
        "routes": sorted({str(trace["route"]) for trace in traces}),
    }
