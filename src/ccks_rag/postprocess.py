"""模型答案清洗与重试判定。

负责移除常见回答前缀、图文引用语和多余句子，并根据空答案、不确定答案、
过长答案等规则判断是否需要重新生成。
"""

from __future__ import annotations

import re


PREFIX_PATTERNS = [
    r"^答案(?:是|为)?[:：]\s*",
    r"^答[:：]\s*",
    r"^根据(?:图中|图示|文本|专利描述|文件中)?(?:可知|可以看出)?[,，:：]?\s*",
    r"^由(?:图|文本)(?:可知|可以看出)[,，:：]?\s*",
]

REFERENCE_PATTERNS = [
    r"如图(?:所示)?",
    r"见图\d*",
    r"参考图\d*",
    r"根据图中(?:可知|可以看出)",
]

UNCERTAIN_PHRASES = ("无法确定", "不能确定", "未提及", "不知道")


def clean_answer(answer: str, route_type: str | None = None) -> str:
    text = (answer or "").strip()
    for pattern in PREFIX_PATTERNS:
        text = re.sub(pattern, "", text).strip()
    for pattern in REFERENCE_PATTERNS:
        text = re.sub(pattern, "", text).strip(" ，,。；;")
    if route_type in {"page_spatial", "page_component", "page_flow", "general_visual", "text_qa"}:
        text = keep_first_sentence(text)
    text = text.strip(" \t\r\n，,。；;：:")
    return text


def keep_first_sentence(text: str) -> str:
    for sep in ("。", "；", ";", "\n"):
        if sep in text:
            return text.split(sep, 1)[0].strip()
    return text.strip()


def needs_retry(answer: str, route_type: str, max_chars: int = 80) -> bool:
    cleaned = clean_answer(answer, route_type)
    if not cleaned:
        return True
    if any(phrase in cleaned for phrase in UNCERTAIN_PHRASES):
        return True
    if len(cleaned) > max_chars:
        return True
    if route_type in {"page_spatial", "page_component"} and any(word in cleaned for word in ("因为", "所以", "可以看出", "根据")):
        return True
    return False
