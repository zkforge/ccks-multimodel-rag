"""RAG 推理流水线编排。

负责按问题路由选择文本问答或视觉问答路径，串联检索、证据构造、rerank、
vLLM 调用、答案清洗、trace 记录和运行产物落盘。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ccks_rag.bm25_store import BM25Store, HybridRetriever
from ccks_rag.config import dump_config
from ccks_rag.embeddings import build_embedding_model
from ccks_rag.evidence import EvidenceBuilder
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.milvus_store import DenseRetriever, DenseVectorStore
from ccks_rag.postprocess import clean_answer
from ccks_rag.reranker import build_reranker
from ccks_rag.router import route_question
from ccks_rag.text_qa import TextQA
from ccks_rag.visual_qa import VisualPageQA
from ccks_rag.vllm_client import VLLMClient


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
        evidence_builder: EvidenceBuilder | None = None,
        visual_qa: VisualPageQA | None = None,
        text_qa: TextQA | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever or FakeRetriever()
        self.generator = generator or FakeGenerator()
        self.evidence_builder = evidence_builder
        self.visual_qa = visual_qa
        self.text_qa = text_qa

    def run(
        self,
        input_path: str | Path,
        split: str,
        output_dir: str | Path,
        limit_docs: int | None = None,
        route_filter: set[str] | None = None,
        doc_filter: set[str] | None = None,
        resume: bool = False,
    ) -> dict[str, Path]:
        rows = select_rows(read_jsonl(input_path), limit_docs=limit_docs, route_filter=route_filter, doc_filter=doc_filter)
        run_dir = Path(output_dir)
        predictions_path = run_dir / "predictions.jsonl"
        traces_path = run_dir / "traces.jsonl"
        existing_predictions = read_jsonl(predictions_path) if resume and predictions_path.exists() else []
        existing_traces = read_jsonl(traces_path) if resume and traces_path.exists() else []
        completed_ids = {row["id"] for row in existing_predictions}
        predictions: list[dict[str, Any]] = list(existing_predictions)
        traces: list[dict[str, Any]] = list(existing_traces)

        for row in rows:
            if row["id"] in completed_ids:
                continue
            prediction, trace = self.run_one(row, split)
            predictions.append(prediction)
            traces.append(trace)

        run_dir.mkdir(parents=True, exist_ok=True)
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
        if route["needs_image"] and self.evidence_builder and self.visual_qa:
            page_evidence = self.evidence_builder.build_for_page(row, split, int(route["page"]))
            visual_result = self.visual_qa.answer(
                question=question,
                page_evidence=page_evidence,
                route=route,
                retrieved_texts=[str(item["text"]) for item in evidence],
            )
            prediction = {"id": row["id"], "answer": visual_result.answer}
            trace = {
                "id": row["id"],
                "split": split,
                "document": document,
                "question": question,
                "route": route["type"],
                "raw_answer": visual_result.raw_answer,
                "final_answer": visual_result.answer,
                "retry_count": visual_result.retry_count,
                "retrieved_chunk_ids": [item["chunk_id"] for item in evidence],
                "retrieval_top_k": route["retrieval_top_k"],
                "page": route["page"],
                "image_path": visual_result.image_path,
                "prompt_preview": visual_result.prompt[:300],
                "vllm_latency_ms": visual_result.latency_ms,
            }
            return prediction, trace

        if route["type"] == "text_qa" and self.text_qa:
            text_result = self.text_qa.answer(question, evidence)
            prediction = {"id": row["id"], "answer": text_result.answer}
            trace = {
                "id": row["id"],
                "split": split,
                "document": document,
                "question": question,
                "route": route["type"],
                "raw_answer": text_result.raw_answer,
                "final_answer": text_result.answer,
                "retry_count": text_result.retry_count,
                "retrieved_chunk_ids": [item["chunk_id"] for item in evidence],
                "reranked_chunk_ids": [item["chunk_id"] for item in text_result.reranked],
                "prompt_preview": text_result.prompt[:300],
                "vllm_latency_ms": text_result.latency_ms,
            }
            return prediction, trace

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


def build_vllm_runner(config: dict[str, Any], fake_embedding: bool = False) -> PipelineRunner:
    vllm_config = config.get("vllm", {})
    client = VLLMClient(
        base_url=str(vllm_config.get("base_url", "http://127.0.0.1:8000/v1")),
        api_key=str(vllm_config.get("api_key", "EMPTY")),
        model=str(vllm_config.get("model", "ccks-qwen-vl")),
        timeout=float(vllm_config.get("timeout", 120)),
        max_retries=int(vllm_config.get("max_retries", 1)),
    )
    retriever = build_index_retriever(config, fake_embedding=fake_embedding)
    return PipelineRunner(
        config=config,
        retriever=retriever,
        generator=FakeGenerator(),
        evidence_builder=EvidenceBuilder(config),
        visual_qa=VisualPageQA(client=client, config=config),
        text_qa=TextQA(client=client, reranker=build_reranker(config), config=config),
    )


def build_index_retriever(config: dict[str, Any], fake_embedding: bool = False) -> Any:
    embedding_model = build_embedding_model(config, fake=fake_embedding)
    dense = DenseRetriever(DenseVectorStore(config["retrieval"]["database_path"]), embedding_model)
    if str(config.get("retrieval", {}).get("backend", "dense")) != "hybrid":
        return dense
    retrieval = config["retrieval"]
    return HybridRetriever(
        dense_retriever=dense,
        sparse_store=BM25Store(retrieval["bm25_index_path"]),
        dense_top_k=int(retrieval.get("dense_top_k", 20)),
        sparse_top_k=int(retrieval.get("bm25_top_k", 20)),
    )


def select_rows(
    rows: list[dict[str, Any]],
    limit_docs: int | None = None,
    route_filter: set[str] | None = None,
    doc_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    selected = rows
    if doc_filter:
        selected = [row for row in selected if str(row.get("document", "")) in doc_filter]
    if route_filter:
        selected = [row for row in selected if str(route_question(str(row.get("question", "")))["type"]) in route_filter]
    if not limit_docs:
        return selected
    documents: list[str] = []
    for row in selected:
        document = str(row["document"])
        if document not in documents:
            documents.append(document)
        if len(documents) >= limit_docs:
            break
    allowed_documents = set(documents)
    return [row for row in selected if row["document"] in allowed_documents]


def contract_metrics(predictions: list[dict[str, Any]], traces: list[dict[str, Any]]) -> dict[str, Any]:
    by_route: dict[str, int] = {}
    for trace in traces:
        route = str(trace["route"])
        by_route[route] = by_route.get(route, 0) + 1
    return {
        "pred_count": len(predictions),
        "trace_count": len(traces),
        "routes": sorted({str(trace["route"]) for trace in traces}),
        "by_route": by_route,
    }
