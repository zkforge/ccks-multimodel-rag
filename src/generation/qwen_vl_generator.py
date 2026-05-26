"""
Qwen-VL 32B 推理封装。

默认从本地合并后的 Qwen2.5-VL 32B checkpoint 目录加载模型权重，支持：
- 纯文本 RAG 上下文问答
- 图片 + 文本多模态问答
- 短答案约束，适配当前评测口径
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from qwen_vl_utils import process_vision_info
except ImportError:  # pragma: no cover - 运行到图片输入时会显式报错
    process_vision_info = None

logger = logging.getLogger(__name__)

DEFAULT_QWEN_VL_MODEL_PATH = (
    "/home/zhoukai/code/project/ccks2025/output/merged_qwen25_vl_32b_ckpt220"
)

DEFAULT_SYSTEM_PROMPT = "你是工业专利图文问答助手。"


@dataclass(frozen=True)
class GenerationConfig:
    """生成参数。"""

    max_new_tokens: int = 96
    temperature: float = 0.0
    top_p: float = 0.9
    repetition_penalty: float = 1.05


def format_retrieved_contexts(
    contexts: Sequence[Any],
    max_contexts: int = 6,
    max_chars_per_context: int = 900,
) -> str:
    """将检索结果格式化为模型可读上下文。

    Args:
        contexts: ``SearchResult``、dict 或字符串列表。
        max_contexts: 最多保留多少条检索上下文。
        max_chars_per_context: 单条上下文最大字符数。

    Returns:
        带来源信息的上下文字符串。
    """
    lines: list[str] = []

    for idx, item in enumerate(contexts[:max_contexts], start=1):
        if isinstance(item, str):
            content = item
            source = ""
        elif isinstance(item, dict):
            content = str(item.get("content", ""))
            source = _format_source(
                doc_id=item.get("doc_id", ""),
                chunk_id=item.get("chunk_id") or item.get("id", ""),
                section=item.get("section", ""),
                page_start=item.get("page_start", ""),
                page_end=item.get("page_end", ""),
            )
        else:
            content = str(getattr(item, "content", ""))
            source = _format_source(
                doc_id=getattr(item, "doc_id", ""),
                chunk_id=getattr(item, "chunk_id", ""),
                section=getattr(item, "section", ""),
                page_start=getattr(item, "page_start", ""),
                page_end=getattr(item, "page_end", ""),
            )

        content = content.strip()
        if not content:
            continue

        if len(content) > max_chars_per_context:
            content = content[:max_chars_per_context].rstrip() + "..."

        header = f"[上下文{idx}]"
        if source:
            header += f" {source}"
        lines.append(f"{header}\n{content}")

    return "\n\n".join(lines)


def build_answer_prompt(
    question: str,
    context_text: str = "",
    has_images: bool = False,
) -> str:
    """构造与 SFT 训练格式对齐的短答案提示词。"""
    question = question.strip()
    context_text = context_text.strip()

    task_desc = (
        "根据给定的专利页面图片回答问题。"
        if has_images
        else "根据给定的专利文档内容回答问题。"
    )

    constraint1 = (
        "1. 只依据给定图片中的可见信息回答，不要臆测。"
        if has_images
        else "1. 只依据给定文档中的信息回答，不要臆测。"
    )

    parts = [
        f"【任务】{task_desc}",
        "【约束】",
        constraint1,
        "2. 仅输出最终答案，不要输出分析过程。",
        "3. 答案尽量简短、准确。",
    ]

    if context_text:
        parts.append(context_text)

    parts.extend(
        [
            "请你在分析专利内容后，回答我的问题：",
            f"【我的问题】【{question}】",
            "【输出】",
            "请只输出一行最终答案：",
        ]
    )

    return "\n".join(parts)


class QwenVLGenerator:
    """Qwen-VL 32B 本地推理器。

    Args:
        model_path: 本地模型权重目录，默认使用当前机器上的合并后 32B checkpoint。
        device_map: Transformers device map。32B 默认用 ``auto`` 分配多卡。
        torch_dtype: ``bfloat16`` / ``float16`` / ``float32``。
        attn_implementation: 注意力实现，默认 ``sdpa``，不额外依赖 flash-attn。
        min_pixels: 视觉输入最小像素，用于 Qwen-VL processor。
        max_pixels: 视觉输入最大像素，控制显存占用。
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_QWEN_VL_MODEL_PATH,
        device_map: str = "auto",
        torch_dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        min_pixels: int = 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
    ):
        self.model_path = Path(model_path)
        self.device_map = device_map
        self.torch_dtype = _resolve_torch_dtype(torch_dtype)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Qwen-VL 模型目录不存在: {self.model_path}")

        logger.info("加载 Qwen-VL 模型: %s", self.model_path)
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=self.torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("Qwen-VL 模型加载完成")

    def answer(
        self,
        question: str,
        contexts: Sequence[Any] | None = None,
        image_paths: Sequence[str | Path] | None = None,
        generation_config: GenerationConfig | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_contexts: int = 6,
        max_chars_per_context: int = 900,
    ) -> str:
        """基于问题、检索上下文和可选图片生成答案。

        Args:
            question: 用户问题。
            contexts: 检索结果列表，支持 ``SearchResult``、dict 或字符串。
            image_paths: 可选图片路径列表。
            generation_config: 生成参数。
            system_prompt: 系统提示词。
            max_contexts: 最多使用多少条上下文。
            max_chars_per_context: 单条上下文最大字符数。

        Returns:
            模型生成的短答案。
        """
        context_text = format_retrieved_contexts(
            list(contexts or []),
            max_contexts=max_contexts,
            max_chars_per_context=max_chars_per_context,
        )
        prompt = build_answer_prompt(
            question, context_text, has_images=bool(image_paths)
        )
        return self.generate(
            prompt=prompt,
            image_paths=image_paths,
            system_prompt=system_prompt,
            generation_config=generation_config,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        image_paths: Sequence[str | Path] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        generation_config: GenerationConfig | None = None,
    ) -> str:
        """底层生成接口。"""
        if generation_config is None:
            generation_config = GenerationConfig()

        messages = self._build_messages(
            prompt=prompt,
            image_paths=image_paths or [],
            system_prompt=system_prompt,
        )
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        images, videos = self._extract_vision_inputs(messages)
        processor_kwargs: dict[str, Any] = {
            "text": [text],
            "padding": True,
            "return_tensors": "pt",
        }
        if images is not None:
            processor_kwargs["images"] = images
        if videos is not None:
            processor_kwargs["videos"] = videos

        inputs = self.processor(
            **processor_kwargs,
        )
        inputs = inputs.to(self._first_model_device())

        do_sample = generation_config.temperature > 0
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": generation_config.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": generation_config.repetition_penalty,
        }
        if do_sample:
            generate_kwargs["temperature"] = generation_config.temperature
            generate_kwargs["top_p"] = generation_config.top_p

        generated_ids = self.model.generate(**inputs, **generate_kwargs)
        trimmed_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return output.strip()

    def _build_messages(
        self,
        prompt: str,
        image_paths: Iterable[str | Path],
        system_prompt: str,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []

        for image_path in image_paths:
            path = Path(image_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"图片不存在: {path}")
            content.append({"type": "image", "image": str(path)})

        content.append({"type": "text", "text": prompt})
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

    def _extract_vision_inputs(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[list[Any] | None, list[Any] | None]:
        has_vision = any(
            part.get("type") in {"image", "video"}
            for message in messages
            for part in _as_content_parts(message.get("content"))
        )
        if not has_vision:
            return None, None

        if process_vision_info is None:
            raise RuntimeError(
                "图片/视频输入需要安装 qwen-vl-utils。请运行：uv sync"
            )

        return process_vision_info(messages)

    def _first_model_device(self) -> torch.device:
        device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(device_map, dict):
            for device in device_map.values():
                if isinstance(device, int):
                    return torch.device(f"cuda:{device}")
                if isinstance(device, str) and device not in {"cpu", "disk", "meta"}:
                    return torch.device(device)

        return next(self.model.parameters()).device


def _format_source(
    doc_id: Any,
    chunk_id: Any,
    section: Any,
    page_start: Any,
    page_end: Any,
) -> str:
    parts: list[str] = []
    if doc_id:
        parts.append(f"doc={doc_id}")
    if chunk_id:
        parts.append(f"chunk={chunk_id}")
    if section:
        parts.append(f"section={section}")
    if page_start != "" and page_end != "":
        parts.append(f"page={page_start}-{page_end}")
    return " | ".join(parts)


def _resolve_torch_dtype(name: str) -> torch.dtype:
    normalized = name.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"不支持的 torch_dtype: {name}")


def _as_content_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return [part for part in content if isinstance(part, dict)]
    return []
