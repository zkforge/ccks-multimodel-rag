"""MinerU 输出读取与页文本规范化。

兼容 content_list、middle 和 markdown 等常见 MinerU 产物，
将不同结构统一转换为按 1-based 页码组织的 PageBlock 列表。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PageBlock:
    page: int
    text: str
    block_id: str | None = None
    bbox: list[float] | None = None


def read_mineru_pages(output_dir: str | Path) -> dict[int, list[PageBlock]]:
    directory = Path(output_dir)
    if not directory.exists():
        raise FileNotFoundError(f"MinerU 输出目录不存在: {directory}")
    for pattern in ("content_list.json", "*content_list.json", "middle.json", "*middle.json"):
        for path in _find_files(directory, pattern):
            return _read_json_pages(path)
    for markdown_path in _find_files(directory, "markdown.md") + _find_files(directory, "*.md"):
        text = markdown_path.read_text(encoding="utf-8")
        return {1: [PageBlock(page=1, text=text, block_id="markdown")]}
    raise FileNotFoundError(f"MinerU 输出缺少 content_list.json、middle.json 或 markdown.md: {directory}")


def _find_files(directory: Path, pattern: str) -> list[Path]:
    direct = directory / pattern
    if "*" not in pattern and direct.exists():
        return [direct]
    return sorted(path for path in directory.rglob(pattern) if path.is_file())


def _read_json_pages(path: Path) -> dict[int, list[PageBlock]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = _flatten_items(data)
    raw_pages = [_raw_page(item) for item in items if _text(item)]
    min_page = min(raw_pages) if raw_pages else 1
    zero_based = min_page == 0

    pages: dict[int, list[PageBlock]] = {}
    for index, item in enumerate(items):
        text = _text(item)
        if not text:
            continue
        page = normalize_page_number(_raw_page(item), zero_based=zero_based)
        pages.setdefault(page, []).append(
            PageBlock(
                page=page,
                text=text,
                block_id=str(item.get("id") or item.get("block_id") or index),
                bbox=item.get("bbox"),
            )
        )
    return pages


def _flatten_items(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("content", "pages", "blocks", "pdf_info"):
            value = data.get(key)
            if isinstance(value, list):
                return _flatten_nested(value)
        return _flatten_nested([data])
    return []


def _flatten_nested(values: list[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict):
            nested = value.get("blocks") or value.get("content") or value.get("preproc_blocks")
            if isinstance(nested, list):
                parent_page = _raw_page(value)
                for child in _flatten_nested(nested):
                    child.setdefault("page", parent_page)
                    items.append(child)
            else:
                items.append(value)
        elif isinstance(value, list):
            items.extend(_flatten_nested(value))
    return items


def _raw_page(item: dict[str, Any]) -> int:
    for key in ("page", "page_no", "page_idx", "page_index"):
        if key in item and item[key] is not None:
            return int(item[key])
    return 1


def _text(item: dict[str, Any]) -> str:
    for key in ("text", "content", "md", "markdown"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def normalize_page_number(page: int, zero_based: bool | None = None) -> int:
    if page < 0:
        raise ValueError(f"页码不能为负数: {page}")
    if zero_based is None:
        zero_based = page == 0
    return page + 1 if zero_based else page
