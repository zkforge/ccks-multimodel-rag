"""文本候选重排序器。"""

from __future__ import annotations

from typing import Any, Protocol

class Reranker(Protocol):
    def rerank(self, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        ...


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


def build_reranker(config: dict[str, Any]) -> Reranker:
    reranker = config.get("reranker", {})
    return CrossEncoderReranker(
        model_name=str(reranker.get("model_name", "BAAI/bge-reranker-v2-m3")),
        device=str(reranker.get("device", "cuda")),
    )
