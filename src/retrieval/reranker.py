"""
Qwen3-VL reranker 封装。

用于在 Milvus 向量初召回之后，对少量候选 chunk 做精排。默认模型为
``Qwen/Qwen3-VL-Reranker-2B``，通过 SentenceTransformers 的 CrossEncoder
接口加载。
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from src.embedding.embedder import table_html_to_text
from src.retrieval.search import SearchResult

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
DEFAULT_RERANKER_PROMPT = "Retrieve patent document chunks relevant to the user's question."


class QwenVLReranker:
    """多模态 reranker。

    Args:
        model_name: Hugging Face 模型名或本地模型目录。
        device: 推理设备，通常为 ``"cuda"`` 或 ``"cpu"``。
        batch_size: rerank 批大小。VL CrossEncoder 显存占用较高，建议从 1 或 2 开始。
        prompt: Qwen3-VL-Reranker 的任务指令，官方建议针对任务定制英文指令。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str = "cuda",
        batch_size: int = 1,
        prompt: str = DEFAULT_RERANKER_PROMPT,
    ):
        self._batch_size = batch_size
        self._prompt = prompt

        logger.info(
            "加载 reranker 模型 %s（device=%s, batch_size=%d）",
            model_name,
            device,
            batch_size,
        )
        self.model = CrossEncoder(model_name, device=device)
        logger.info("reranker 模型加载完成")

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """对检索候选重排。

        Args:
            query: 用户问题。
            candidates: 向量检索初召回候选。
            top_k: 重排后返回数量。

        Returns:
            按 reranker 分数降序排列的 SearchResult 列表；返回对象的 ``score``
            字段会替换为 reranker 分数。
        """
        if not candidates:
            return []

        documents = [self._to_reranker_document(candidate) for candidate in candidates]
        pairs = [(query, document) for document in documents]
        has_image = any(
            isinstance(document, dict) and document.get("image")
            for document in documents
        )

        scores = self._predict_scores(pairs=pairs, has_image=has_image)
        ranked: list[SearchResult] = []
        for candidate, score in zip(candidates, scores):
            ranked.append(replace(candidate, score=float(score)))

        ranked.sort(key=lambda result: result.score, reverse=True)
        return ranked[:top_k]

    def _predict_scores(self, pairs: list[tuple[str, Any]], has_image: bool) -> list[float]:
        """调用 CrossEncoder 打分，并处理 Qwen3-VL 图像输入的 cuDNN 兼容问题。"""
        cudnn_was_enabled = torch.backends.cudnn.enabled
        if has_image and cudnn_was_enabled:
            torch.backends.cudnn.enabled = False
            logger.debug("reranker image 输入检测，临时禁用 cuDNN")

        try:
            scores = self.model.predict(
                pairs,
                batch_size=self._batch_size,
                prompt=self._prompt,
            )
        finally:
            if has_image and cudnn_was_enabled:
                torch.backends.cudnn.enabled = True
                logger.debug("cuDNN 已恢复")

        try:
            return [float(score) for score in scores]
        except TypeError:
            return [float(scores)]

    @staticmethod
    def _to_reranker_document(result: SearchResult) -> str | dict[str, str]:
        """将 SearchResult 转成 Qwen3-VL-Reranker 支持的 document 输入。"""
        content = result.content or ""

        if result.chunk_type == "table" and content.lstrip().startswith("<table"):
            content = table_html_to_text(content)

        if result.image_path:
            image_path = Path(result.image_path).expanduser()
            if image_path.exists():
                document: dict[str, str] = {"image": str(image_path.resolve())}
                if content.strip():
                    document["text"] = content
                return document

            logger.debug("reranker 跳过不存在的图片路径: %s", image_path)

        return content
