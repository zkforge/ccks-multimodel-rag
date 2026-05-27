"""文本向量化模型适配层。"""

from __future__ import annotations

import math
from typing import Iterable, Protocol


class EmbeddingModel(Protocol):
    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        ...


class SentenceTransformerEmbedding:
    def __init__(self, model_name: str, device: str = "cuda", normalize: bool = True) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = normalize

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.astype(float).tolist() for vector in vectors]


def build_embedding_model(config: dict[str, object]) -> EmbeddingModel:
    embedding = config.get("embedding", {})
    if not isinstance(embedding, dict):
        embedding = {}
    return SentenceTransformerEmbedding(
        model_name=str(embedding.get("model_name", "BAAI/bge-m3")),
        device=str(embedding.get("device", "cuda")),
        normalize=bool(embedding.get("normalize", True)),
    )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("向量维度不一致")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
