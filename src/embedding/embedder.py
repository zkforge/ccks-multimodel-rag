"""
多模态 embedding 模块。

基于 Qwen3-VL-Embedding-2B 模型，同时支持纯文本、图片+文本、HTML 表格
三种输入的向量化。使用 SentenceTransformer 统一接口，输出 2048 维 dense 向量。

使用示例::

    embedder = Embedder()
    vecs = embedder.encode_multimodal(["一段中文文本", {"text": "图1", "image": "/path/to/img.jpg"}])
"""

from __future__ import annotations

import logging
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Union

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTML table 转纯文本
# ---------------------------------------------------------------------------

class _TableTextExtractor(HTMLParser):
    """从 HTML <table> 中提取纯文本，单元格用 \\t 分隔，行用 \\n 分隔。"""

    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: str = ""
        self._in_td = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "tr":
            self._current_row = []
        elif tag in ("td", "th"):
            self._in_td = True
            self._current_cell = ""

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self._in_td = False
            self._current_row.append(self._current_cell.strip())
        elif tag == "tr":
            if self._current_row:
                self.rows.append(self._current_row)

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._current_cell += data

    def get_text(self) -> str:
        return "\n".join("\t".join(row) for row in self.rows)


def table_html_to_text(html: str) -> str:
    """将 HTML 表格转为 TSV 风格的纯文本字符串。

    Args:
        html: HTML 表格字符串，如 ``<table><tr><td>...</td></tr></table>``。

    Returns:
        制表符分隔、换行符分行的纯文本。
    """
    # 去除 HTML 实体引用 &nbsp; 等
    html = re.sub(r"&[a-zA-Z]+;", "", html)
    extractor = _TableTextExtractor()
    extractor.feed(html)
    return extractor.get_text()


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------

QwenVLInput = Union[str, dict]  # str 或 {"text": str, "image": str|Path}


class Embedder:
    """多模态 embedding 生成器，基于 Qwen3-VL-Embedding-2B。

    Args:
        model_name: HuggingFace 模型标识符。
        device: 推理设备，``"cuda"`` 或 ``"cpu"``。
        batch_size: 批量大小，VL 模型推理较重建议不超过 16。
        use_flash_attn: 是否启用 Flash Attention 2 加速。

    Attributes:
        dim: embedding 向量维度（2048）。
    """

    dim = 2048

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-Embedding-2B",
        device: str = "cuda",
        batch_size: int = 16,
    ):
        self._model_name = model_name
        self._batch_size = batch_size

        # 优先使用 sdpa（PyTorch 内置高效注意力），比 eager 快且无需额外依赖
        model_kwargs: dict = {
            "torch_dtype": "bfloat16",
            "attn_implementation": "sdpa",
        }

        processor_kwargs: dict = {
            "min_pixels": 28 * 28,
            "max_pixels": 600 * 600,
        }

        logger.info("加载模型 %s（device=%s, batch_size=%d）",
                     model_name, device, batch_size)
        self.model = SentenceTransformer(
            model_name,
            model_kwargs=model_kwargs,
            processor_kwargs=processor_kwargs,
            device=device,
        )
        logger.info("模型加载完成，embedding 维度=%d", self.dim)

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def encode(
        self,
        inputs: list[QwenVLInput],
        show_progress: bool = True,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """统一向量化入口。

        Args:
            inputs: 每项为 ``str``（纯文本）或 ``{"text": str, "image": str}``（图文）。
            show_progress: 是否显示进度条。
            batch_size: 覆盖默认 batch_size，None 表示使用构造时的 batch_size。

        Returns:
            shape ``(N, 2048)`` 的 numpy 数组。
        """
        # cuDNN 9.2.0 + Conv3d + bfloat16 存在兼容性 bug（CUDNN_STATUS_NOT_INITIALIZED），
        # Qwen3-VL 视觉编码器的 patch_embed 使用 Conv3d，含图像输入时需临时禁用 cuDNN。
        has_image = any(isinstance(inp, dict) and inp.get("image") for inp in inputs)
        cudnn_was_enabled = torch.backends.cudnn.enabled

        if has_image and cudnn_was_enabled:
            torch.backends.cudnn.enabled = False
            logger.debug("image 输入检测，临时禁用 cuDNN 以绕过 Conv3d 兼容性问题")

        try:
            return self.model.encode(
                inputs,
                batch_size=batch_size if batch_size is not None else self._batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
            )
        finally:
            if has_image and cudnn_was_enabled:
                torch.backends.cudnn.enabled = True
                logger.debug("cuDNN 已恢复")

    def encode_chunks(
        self,
        chunks: list[dict],
        show_progress: bool = True,
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """对 chunk 列表进行向量化，自动根据 chunk_type 选择编码方式。

        处理逻辑：
        - ``text``: 纯文本编码
        - ``image``: 图文多模态编码（caption + 图片路径）
        - ``table``: HTML 转纯文本后编码

        Args:
            chunks: chunk 字典列表，每个 dict 需包含 ``chunk_type``、``content``；
                    image 类型还需 ``images[0]["image_path"]``。
            show_progress: 是否显示进度条。
            batch_size: 覆盖默认 batch_size，None 表示使用构造时的 batch_size。

        Returns:
            ``(embeddings, chunk_ids)``，其中 embeddings 为 (N, 2048) numpy 数组，
            chunk_ids 为对应的 chunk_id 列表。
        """
        inputs: list[QwenVLInput] = []
        chunk_ids: list[str] = []

        for chunk in chunks:
            chunk_type = chunk.get("chunk_type", "text")
            chunk_ids.append(chunk["chunk_id"])

            if chunk_type == "image":
                # 图文多模态编码 — caption (可能为空) + 图片
                caption = chunk.get("content", "") or ""
                images = chunk.get("images", [])
                image_path = ""
                if images:
                    image_path = images[0].get("image_path", "")
                # Qwen3-VL-Embedding-2B 支持本地文件路径
                inputs.append({"text": caption, "image": image_path})
            elif chunk_type == "table":
                # HTML 表格 → 纯文本 → 文本编码
                html = chunk.get("content", "")
                text = table_html_to_text(html) if html else ""
                inputs.append(text)
            else:
                # text 类型 — 纯文本编码
                inputs.append(chunk.get("content", ""))

        embeddings = self.encode(inputs, show_progress=show_progress, batch_size=batch_size)
        return embeddings, chunk_ids

    # ------------------------------------------------------------------
    # 便捷方法
    # ------------------------------------------------------------------

    def encode_texts(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """批量编码纯文本。"""
        return self.encode(texts, show_progress=show_progress)

    def encode_tables(self, html_tables: list[str], show_progress: bool = True) -> np.ndarray:
        """批量编码 HTML 表格（内部先转为纯文本）。"""
        texts = [table_html_to_text(h) if h else "" for h in html_tables]
        return self.encode(texts, show_progress=show_progress)


# ---------------------------------------------------------------------------
# 单文件测试入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    embedder = Embedder()

    # 测试纯文本
    texts = [
        "一种连铸坏导辊装置，包括辊体和轴承座。",
        "本发明涉及钢铁冶金连续铸造技术领域。",
    ]
    vecs = embedder.encode_texts(texts)
    print(f"文本编码结果 shape: {vecs.shape}")
    print(f"文本相似度: {embedder.model.similarity(vecs[0:1], vecs[1:2]).item():.4f}")

    # 测试 HTML table 转文本
    html = "<table><tr><td>申请日</td><td>2001.5.25</td></tr><tr><td>专利号</td><td>01813417.3</td></tr></table>"
    text = table_html_to_text(html)
    print(f"HTML table → 纯文本:\n{text}")
