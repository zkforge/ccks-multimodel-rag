"""文本候选重排序器。

提供测试用 FakeReranker 和真实 CrossEncoderReranker，
用于在生成文本答案前筛选更相关的检索 chunk。
"""

from __future__ import annotations

from typing import Any, Protocol

from ccks_rag.bm25_store import tokenize_chinese


class Reranker(Protocol):
    def rerank(self, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        ...


class FakeReranker:
    def rerank(self, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        query_tokens = set(tokenize_chinese(question))
        scored = []
        for candidate in candidates:
            text_tokens = set(tokenize_chinese(str(candidate.get("text", ""))))
            score = float(len(query_tokens & text_tokens))
            row = dict(candidate)
            row["rerank_score"] = score
            scored.append(row)
        return sorted(scored, key=lambda item: item["rerank_score"], reverse=True)[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cuda") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        pairs = [(question, str(candidate.get("text", ""))) for candidate in candidates]
        scores = self.model.predict(pairs) if pairs else []
        scored = []
        for candidate, score in zip(candidates, scores):
            row = dict(candidate)
            row["rerank_score"] = float(score)
            scored.append(row)
        return sorted(scored, key=lambda item: item["rerank_score"], reverse=True)[:top_k]


def build_reranker(config: dict[str, Any], fake: bool = False) -> Reranker:
    if fake:
        return FakeReranker()
    reranker = config.get("reranker", {})
    return CrossEncoderReranker(
        model_name=str(reranker.get("model_name", "BAAI/bge-reranker-v2-m3")),
        device=str(reranker.get("device", "cuda")),
    )
