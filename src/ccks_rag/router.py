"""问题路由与页码解析规则。

根据问题文本判断是否需要页面图像、选择视觉或文本问答路径，
并抽取显式页码以驱动页面证据构造。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


PAGE_PATTERN = re.compile(r"第\s*([0-9一二三四五六七八九十百零〇]+)\s*页")

CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


@dataclass(frozen=True)
class Route:
    type: str
    page: int | None
    needs_image: bool
    retrieval_top_k: int

    def asdict(self) -> dict[str, object]:
        return {
            "type": self.type,
            "page": self.page,
            "needs_image": self.needs_image,
            "retrieval_top_k": self.retrieval_top_k,
        }


def extract_page_number(question: str) -> int | None:
    match = PAGE_PATTERN.search(question)
    if not match:
        return None
    raw = match.group(1)
    if raw.isdigit():
        return int(raw)
    return chinese_number_to_int(raw)


def chinese_number_to_int(value: str) -> int:
    if not value:
        raise ValueError("页码不能为空")
    if value in CHINESE_DIGITS:
        return CHINESE_DIGITS[value]
    total = 0
    current = 0
    for char in value:
        if char == "百":
            current = max(current, 1) * 100
            total += current
            current = 0
        elif char == "十":
            current = max(current, 1) * 10
            total += current
            current = 0
        elif char in CHINESE_DIGITS:
            current = CHINESE_DIGITS[char]
        else:
            raise ValueError(f"无法解析中文数字: {value}")
    return total + current


def route_question(question: str) -> dict[str, object]:
    page = extract_page_number(question)
    if page is None:
        return Route("text_qa", None, False, 5).asdict()

    if any(word in question for word in ("位置关系", "相对于", "上方", "下方", "左侧", "右侧", "正上方", "正下方")):
        return Route("page_spatial", page, True, 1).asdict()
    if any(word in question for word in ("哪个部件", "编号", "直接连接", "影响", "连接到", "部件")):
        return Route("page_component", page, True, 3).asdict()
    if any(word in question for word in ("流程", "步骤", "前面", "后面", "下一步", "顺序")):
        return Route("page_flow", page, True, 1).asdict()
    return Route("general_visual", page, True, 2).asdict()


def route_needs_retrieval(route_type: str) -> bool:
    return route_type in {"text_qa", "page_component", "general_visual", "page_spatial"}
