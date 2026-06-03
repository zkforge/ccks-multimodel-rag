"""文本问答与视觉问答 prompt 构造。

集中定义模型输入模板，尽量贴近当前 Qwen-VL SFT 使用的短答案格式。
"""

from __future__ import annotations

from typing import Iterable


def _format_contexts(contexts: Iterable[str], max_chars_per_context: int = 900) -> str:
    lines: list[str] = []
    for index, text in enumerate((item.strip() for item in contexts if item and item.strip()), start=1):
        content = text
        if len(content) > max_chars_per_context:
            content = content[:max_chars_per_context].rstrip() + "..."
        lines.append(f"[上下文{index}]\n{content}")
    return "\n\n".join(lines)


def _build_answer_prompt(question: str, context_text: str = "", has_images: bool = False) -> str:
    task_desc = "根据给定的专利页面图片回答问题。" if has_images else "根据给定的专利文档内容回答问题。"
    constraint1 = "1. 只依据给定图片中的可见信息回答，不要臆测。" if has_images else "1. 只依据给定文档中的信息回答，不要臆测。"
    parts = [
        f"【任务】{task_desc}",
        "【约束】",
        constraint1,
        "2. 仅输出最终答案，不要输出分析过程。",
        "3. 答案尽量简短、准确。",
    ]
    if context_text.strip():
        parts.append(context_text.strip())
    parts.extend(
        [
            "请你在分析专利内容后，回答我的问题：",
            f"【我的问题】【{question.strip()}】",
            "【输出】",
            "请只输出一行最终答案：",
        ]
    )
    return "\n".join(parts)


def build_visual_prompt(question: str, page_text: str = "", retrieved_texts: Iterable[str] | None = None) -> str:
    contexts: list[str] = []
    if page_text:
        contexts.append(f"目标页文本：\n{page_text}")
    supplement = "\n\n".join(text for text in (retrieved_texts or []) if text)
    if supplement:
        contexts.append(f"补充检索文本：\n{supplement}")
    return _build_answer_prompt(question=question, context_text=_format_contexts(contexts), has_images=True)


def build_text_prompt(question: str, contexts: Iterable[str]) -> str:
    context_text = _format_contexts([f"检索文本：\n{text}" for text in contexts if text])
    return _build_answer_prompt(question=question, context_text=context_text, has_images=False)
