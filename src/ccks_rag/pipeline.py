"""RAG 推理流水线编排。

负责按问题路由选择文本问答或视觉问答路径，串联检索、证据构造、rerank、
vLLM 调用、答案清洗、trace 记录和运行产物落盘。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ccks_rag.bm25_store import BM25Store, HybridRetriever
from ccks_rag.config import dump_config
from ccks_rag.embeddings import build_embedding_model
from ccks_rag.evidence import EvidenceBuilder
from ccks_rag.jsonl import append_jsonl, read_jsonl, write_jsonl
from ccks_rag.milvus_store import DenseRetriever, DenseVectorStore
from ccks_rag.reranker import build_reranker
from ccks_rag.router import route_question
from ccks_rag.text_qa import TextQA
from ccks_rag.visual_qa import VisualPageQA
from ccks_rag.vllm_client import VLLMClient


class Retriever(Protocol):
    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        ...


class PipelineRunner:
    def __init__(
        self,
        config: dict[str, Any],
        retriever: Retriever,
        evidence_builder: EvidenceBuilder | None = None,
        visual_qa: VisualPageQA | None = None,
        text_qa: TextQA | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever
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
        progress_every: int = 10,
        incremental_write: bool = True,
        continue_on_error: bool = False,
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
        pending_rows = [row for row in rows if row["id"] not in completed_ids]
        total_rows = len(rows)
        skipped_count = total_rows - len(pending_rows)

        run_dir.mkdir(parents=True, exist_ok=True)
        if incremental_write and not resume:
            write_jsonl(predictions_path, [])
            write_jsonl(traces_path, [])

        if progress_every > 0:
            print(
                f"progress: start total={total_rows} pending={len(pending_rows)} skipped={skipped_count}",
                flush=True,
            )

        for index, row in enumerate(pending_rows, start=1):
            try:
                prediction, trace = self.run_one(row, split)
            except Exception as exc:
                if not continue_on_error:
                    raise
                prediction, trace = build_failed_result(row, split, exc)
            predictions.append(prediction)
            traces.append(trace)
            if incremental_write:
                append_jsonl(predictions_path, [prediction])
                append_jsonl(traces_path, [trace])
            if progress_every > 0 and (index % progress_every == 0 or index == len(pending_rows)):
                done_count = skipped_count + index
                print(
                    f"progress: done={done_count}/{total_rows} current_id={row['id']} new={index}/{len(pending_rows)}",
                    flush=True,
                )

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

        if route["needs_image"]:
            raise RuntimeError(f"视觉问答组件未初始化，无法处理 route={route['type']}")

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

        raise RuntimeError(f"文本问答组件未初始化，无法处理 route={route['type']}")


def build_vllm_runner(config: dict[str, Any]) -> PipelineRunner:
    vllm_config = config.get("vllm", {})
    client = VLLMClient(
        base_url=str(vllm_config.get("base_url", "http://127.0.0.1:8000/v1")),
        api_key=str(vllm_config.get("api_key", "EMPTY")),
        model=str(vllm_config.get("model", "ccks-qwen-vl")),
        timeout=float(vllm_config.get("timeout", 120)),
        max_retries=int(vllm_config.get("max_retries", 1)),
        system_prompt=str(vllm_config.get("system_prompt", "")) or None,
    )
    retriever = build_index_retriever(config)
    return PipelineRunner(
        config=config,
        retriever=retriever,
        evidence_builder=EvidenceBuilder(config),
        visual_qa=VisualPageQA(client=client, config=config),
        text_qa=TextQA(client=client, reranker=build_reranker(config), config=config),
    )


def build_index_retriever(config: dict[str, Any]) -> Any:
    embedding_model = build_embedding_model(config)
    retrieval = config["retrieval"]
    dense = DenseRetriever(
        DenseVectorStore(
            retrieval["database_path"],
            collection_name=str(retrieval.get("collection_name", "ccks_chunks")),
        ),
        embedding_model,
    )
    if str(config.get("retrieval", {}).get("backend", "dense")) != "hybrid":
        return dense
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


def build_failed_result(row: dict[str, Any], split: str, exc: Exception) -> tuple[dict[str, Any], dict[str, Any]]:
    question = str(row.get("question", ""))
    route = route_question(question)
    prediction = {"id": row["id"], "answer": ""}
    trace = {
        "id": row["id"],
        "split": split,
        "document": str(row.get("document", "")),
        "question": question,
        "route": str(route["type"]),
        "status": "failed",
        "raw_answer": "",
        "final_answer": "",
        "retry_count": 0,
        "retrieved_chunk_ids": [],
        "retrieval_top_k": route.get("retrieval_top_k"),
        "page": route.get("page"),
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }
    return prediction, trace
