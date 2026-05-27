"""文本向量化模型适配层。

提供测试用确定性 embedding 和真实 SentenceTransformer embedding 的统一接口，
让索引构建与检索逻辑不直接依赖具体模型实现。
"""

from __future__ import annotations

import math
from hashlib import blake2b
from typing import Iterable, Protocol


class EmbeddingModel(Protocol):
    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        ...


class FakeEmbeddingModel:
    """测试用确定性 embedding：字符 n-gram hashing，避免下载模型。"""

    def __init__(self, dim: int = 64, normalize: bool = True) -> None:
        self.dim = dim
        self.normalize = normalize

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = list(_char_ngrams(text))
        for token in tokens:
            digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return _normalize(vector) if self.normalize else vector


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


def build_embedding_model(config: dict[str, object], fake: bool = False) -> EmbeddingModel:
    embedding = config.get("embedding", {})
    if not isinstance(embedding, dict):
        embedding = {}
    if fake:
        return FakeEmbeddingModel(normalize=bool(embedding.get("normalize", True)))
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


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _char_ngrams(text: str) -> Iterable[str]:
    stripped = "".join(text.lower().split())
    if not stripped:
        return []
    grams: list[str] = list(stripped)
    grams.extend(stripped[index : index + 2] for index in range(max(0, len(stripped) - 1)))
    return grams
