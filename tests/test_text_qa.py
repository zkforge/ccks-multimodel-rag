"""验证文本问答路由、文档内检索和短答案后处理。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ccks_rag.chunking import Chunk
from ccks_rag.milvus_store import DenseRetriever, DenseVectorStore
from ccks_rag.router import route_question
from ccks_rag.text_qa import TextQA


def test_text_qa_route_does_not_require_image() -> None:
    route = route_question("根据专利文本，该装置的主要功能是什么？")

    assert route["type"] == "text_qa"
    assert route["needs_image"] is False
    assert route["page"] is None


def test_text_qa_retrieves_only_current_document_chunks(tmp_path: Path) -> None:
    store = DenseVectorStore(tmp_path / "dense.jsonl")
    embedding = _KeywordEmbeddingModel()
    store.upsert([_chunk("train", "doc-a.pdf", "目标装置用于液压控制")], embedding)
    store.upsert([_chunk("train", "doc-b.pdf", "目标装置用于温度控制")], embedding)
    retriever = DenseRetriever(store, embedding)

    results = retriever.retrieve("目标装置用于什么？", "train", "doc-a.pdf", top_k=10)

    assert results
    assert {row["document"] for row in results} == {"doc-a.pdf"}


def test_reranker_reorders_candidates_before_prompt() -> None:
    candidates = [
        {"chunk_id": "a", "text": "无关文本"},
        {"chunk_id": "b", "text": "液压控制 目标功能"},
    ]

    reranked = _OverlapReranker().rerank("目标功能是什么？液压控制", candidates, top_k=2)

    assert reranked[0]["chunk_id"] == "b"


def test_text_qa_prediction_is_short_answer(tmp_path: Path) -> None:
    qa = TextQA(
        client=_StaticClient(answer="答案是：液压控制。该装置还包括其他结构。"),
        reranker=_OverlapReranker(),
        config={"retrieval": {"rerank_top_k": 2}, "vllm": {"max_retries": 0}, "generation": {"retry_on_too_long_chars": 80}},
    )

    result = qa.answer(
        "该装置的主要功能是什么？",
        [{"chunk_id": "a", "text": "该装置的主要功能是液压控制。"}],
    )

    assert result.answer == "液压控制"
    assert result.raw_answer.startswith("答案是")


class _KeywordEmbeddingModel:
    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        vocabulary = ["目标", "装置", "用于", "液压", "温度", "控制"]
        return [[float(text.count(token)) for token in vocabulary] for text in texts]


class _OverlapReranker:
    def rerank(self, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        scored = []
        for candidate in candidates:
            text = str(candidate.get("text", ""))
            score = sum(1 for token in ("目标", "功能", "液压", "控制") if token in question and token in text)
            row = dict(candidate)
            row["rerank_score"] = float(score)
            scored.append(row)
        return sorted(scored, key=lambda item: item["rerank_score"], reverse=True)[:top_k]


class _StaticClient:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def chat(self, prompt: str, image_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        return {"content": self.answer, "raw": {"model": "local-test"}}


def _chunk(split: str, document: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{split}:{document}:p0001:block_text:0000",
        split=split,
        document=document,
        page=1,
        chunk_type="block_text",
        text=text,
    )
