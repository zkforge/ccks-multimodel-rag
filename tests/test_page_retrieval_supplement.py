"""验证视觉问答路径中的显式页码和补充检索文本。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from ccks_rag.pipeline import PipelineRunner
from ccks_rag.visual_qa import VisualPageQA


def test_explicit_page_is_not_overridden_by_retrieval(tmp_path: Path) -> None:
    retriever = _Retriever([_chunk("train", "doc.pdf", page=3)])
    runner = _runner(tmp_path, retriever)

    _, trace = runner.run_one({"id": 1, "document": "doc.pdf", "question": "请说明第7页中编号1是哪个部件？"}, "train")

    assert trace["page"] == 7
    assert runner.evidence_builder.requests[0]["page"] == 7  # type: ignore[union-attr]
    assert trace["retrieved_chunk_ids"] == ["train:doc.pdf:p0003:block_text:0000"]


def test_page_component_uses_page_text_and_topk_chunks(tmp_path: Path) -> None:
    retriever = _Retriever([_chunk("train", "doc.pdf", page=7, index=index) for index in range(5)])
    client = _StaticClient(answer="答案：部件A")
    runner = _runner(tmp_path, retriever, client)

    _, trace = runner.run_one({"id": 1, "document": "doc.pdf", "question": "第7页中编号1影响哪个部件？"}, "train")

    request = client.requests[0]
    assert "目标页文本" in request["prompt"]
    assert "补充检索文本" in request["prompt"]
    assert trace["retrieval_top_k"] == 3
    assert len(trace["retrieved_chunk_ids"]) == 3


def test_page_spatial_uses_zero_or_one_retrieved_chunk(tmp_path: Path) -> None:
    retriever = _Retriever([_chunk("train", "doc.pdf", page=7, index=index) for index in range(5)])
    runner = _runner(tmp_path, retriever)

    _, trace = runner.run_one({"id": 1, "document": "doc.pdf", "question": "第7页中A位于B上方吗？"}, "train")

    assert trace["route"] == "page_spatial"
    assert trace["retrieval_top_k"] <= 1
    assert len(trace["retrieved_chunk_ids"]) <= 1


def test_retrieval_supplement_never_crosses_document(tmp_path: Path) -> None:
    retriever = _Retriever([_chunk("train", "doc.pdf", page=7), _chunk("train", "other.pdf", page=7)])
    runner = _runner(tmp_path, retriever)

    _, trace = runner.run_one({"id": 1, "document": "doc.pdf", "question": "第7页中编号1影响哪个部件？"}, "train")

    assert trace["retrieved_chunk_ids"]
    assert all(":doc.pdf:" in chunk_id for chunk_id in trace["retrieved_chunk_ids"])


class _EvidenceBuilder:
    def __init__(self, image_path: Path) -> None:
        self.image_path = image_path
        self.requests: list[dict[str, Any]] = []

    def build_for_page(self, item: dict[str, Any], split: str, page: int) -> dict[str, Any]:
        self.requests.append({"item": item, "split": split, "page": page})
        return {
            "id": item["id"],
            "split": split,
            "document": item["document"],
            "question": item["question"],
            "page": page,
            "image_path": str(self.image_path),
            "page_text": f"第{page}页目标页文本",
        }


class _Retriever:
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks

    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        return [
            chunk
            for chunk in self.chunks
            if chunk["split"] == split and chunk["document"] == document
        ][:top_k]


def _runner(tmp_path: Path, retriever: _Retriever, client: "_StaticClient | None" = None) -> PipelineRunner:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(image_path, format="JPEG")
    config = {"vllm": {"max_retries": 0, "temperature": 0, "max_tokens": 128}, "generation": {"retry_on_too_long_chars": 80}}
    return PipelineRunner(
        config=config,
        retriever=retriever,  # type: ignore[arg-type]
        evidence_builder=_EvidenceBuilder(image_path),  # type: ignore[arg-type]
        visual_qa=VisualPageQA(client=client or _StaticClient(answer="答案：部件A"), config=config),
    )


def _chunk(split: str, document: str, page: int, index: int = 0) -> dict[str, Any]:
    return {
        "chunk_id": f"{split}:{document}:p{page:04d}:block_text:{index:04d}",
        "split": split,
        "document": document,
        "page": page,
        "text": f"{document} 第{page}页补充文本 {index}",
        "score": 1.0,
    }


class _StaticClient:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.requests: list[dict[str, Any]] = []

    def chat(self, prompt: str, image_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        self.requests.append({"prompt": prompt, "image_path": str(image_path) if image_path else None, **kwargs})
        return {"content": self.answer, "raw": {"model": "local-test"}}
