"""页面级多模态证据构造。

根据问题中的页码定位 MinerU 文本与 PDF 页面图像，必要时渲染页图缓存，
为视觉问答路径提供结构化 page_evidence。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ccks_rag.jsonl import append_jsonl
from ccks_rag.mineru_reader import read_mineru_pages
from ccks_rag.render_pages import page_image_name, render_pdf_page
from ccks_rag.router import extract_page_number


class EvidenceBuilder:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.work_dir = Path(config.get("project", {}).get("work_dir", "work"))
        self.parse_error_log = self.work_dir / "logs" / "parse_errors.jsonl"

    def build(self, item: dict[str, Any], split: str) -> dict[str, Any]:
        page = extract_page_number(str(item.get("question", "")))
        if page is None:
            raise ValueError("问题中未包含显式页码，不能构造页面证据")
        return self.build_for_page(item, split, page)

    def build_for_page(self, item: dict[str, Any], split: str, page: int) -> dict[str, Any]:
        document = str(item["document"])
        mineru_dir = Path(self.config["mineru"]["output_root"]) / split / document
        pdf_path = Path(self.config["data"][f"{split}_documents_dir"]) / document
        image_dir = Path(self.config["render"]["output_root"]) / split / document
        image_path = image_dir / page_image_name(page, self.config["render"].get("image_format", "jpeg"))

        try:
            pages = read_mineru_pages(mineru_dir)
            if page not in pages:
                raise KeyError(f"MinerU 输出缺少第 {page} 页")
            if not image_path.exists():
                render_pdf_page(
                    pdf_path,
                    page,
                    image_dir,
                    dpi=int(self.config["render"].get("dpi", 200)),
                    image_format=str(self.config["render"].get("image_format", "jpeg")),
                    jpeg_quality=int(self.config["render"].get("jpeg_quality", 90)),
                )
            page_text = "\n".join(block.text for block in pages[page])
            return {
                "id": item.get("id"),
                "split": split,
                "document": document,
                "question": item.get("question", ""),
                "page": page,
                "image_path": str(image_path),
                "page_text": page_text,
            }
        except Exception as exc:
            append_jsonl(
                self.parse_error_log,
                [
                    {
                        "id": item.get("id"),
                        "split": split,
                        "document": document,
                        "page": page,
                        "error": str(exc),
                    }
                ],
            )
            raise
