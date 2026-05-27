"""文本问答与视觉问答 prompt 构造。

集中定义模型输入模板，确保不同 QA 路径都遵循“简洁回答、不解释过程”的输出约束。
"""

from __future__ import annotations

from typing import Iterable


def build_visual_prompt(question: str, page_text: str = "", retrieved_texts: Iterable[str] | None = None) -> str:
    supplement = "\n".join(text for text in (retrieved_texts or []) if text)
    parts = [
        "你是工业技术文档问答助手。请只输出简洁答案，不要解释过程。",
        f"问题：{question}",
    ]
    if page_text:
        parts.append(f"目标页文本：\n{page_text}")
    if supplement:
        parts.append(f"补充检索文本：\n{supplement}")
    return "\n\n".join(parts)


def build_text_prompt(question: str, contexts: Iterable[str]) -> str:
    context_text = "\n\n".join(text for text in contexts if text)
    return "\n\n".join(
        [
            "你是工业技术文档问答助手。请根据给定文本回答，只输出一句简洁答案。",
            f"问题：{question}",
            f"检索文本：\n{context_text}",
        ]
    )
