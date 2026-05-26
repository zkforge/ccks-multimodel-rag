"""
PDF 文档解析器 - 使用 MinerU 同步提取多模态内容

功能：
1. 支持单个 PDF 解析。
2. 支持批量串行解析。
3. 支持批量并行解析，适合单 GPU 显存充足场景。
4. 输出统一结构：
   - text_chunks
   - image_chunks
   - table_chunks
   - metadata
"""

import json
import logging
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Any, Optional


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """文本块数据结构"""
    content: str
    page_num: int
    bbox: Optional[List[float]] = None
    chunk_type: str = "text"
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ImageChunk:
    """图片块数据结构"""
    image_path: str
    page_num: int
    bbox: Optional[List[float]] = None
    caption: Optional[str] = None
    chunk_type: str = "image"
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class TableChunk:
    """表格块数据结构"""
    table_content: str
    page_num: int
    bbox: Optional[List[float]] = None
    table_format: str = "markdown"
    chunk_type: str = "table"
    metadata: Optional[Dict[str, Any]] = None


class PDFParser:
    """
    PDF 文档解析器

    使用 MinerU CLI 同步解析工业技术文档，提取：
    - 文本内容
    - 图片/图纸
    - 表格
    - 页面与 bbox 等基础位置信息
    """

    def __init__(
        self,
        output_dir: str = "./data/parsed",
        save_images: bool = True,
        language: str = "ch",
        mineru_cmd: Optional[str] = None,
    ):
        """
        Args:
            output_dir: 解析结果输出目录
            save_images: 是否保留 MinerU 输出的图片路径
            language: 文档语言，默认中文
            mineru_cmd: MinerU 命令名；不传则自动探测 mineru / magic-pdf
        """
        self.output_dir = Path(output_dir)
        self.save_images = save_images
        self.language = language
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.mineru_cmd = mineru_cmd or self._detect_mineru_cli()
        logger.info("使用 MinerU CLI: %s", self.mineru_cmd)

    def _detect_mineru_cli(self) -> str:
        """
        自动探测 MinerU CLI。

        新版本常见命令可能是 mineru；
        旧版本常见命令可能是 magic-pdf。
        """
        for cmd in ["mineru", "magic-pdf"]:
            if shutil.which(cmd):
                return cmd

        raise RuntimeError(
            "未找到 MinerU CLI 命令。\n"
            "请先确认 MinerU 已安装，并且 mineru 或 magic-pdf 在 PATH 中。\n"
            "可尝试：\n"
            "  mineru --version\n"
            "或：\n"
            "  magic-pdf --version"
        )

    def parse(
        self,
        pdf_path: str,
        save_result: bool = True
    ) -> Dict[str, Any]:
        """
        解析单个 PDF 文档。

        Args:
            pdf_path: PDF 文件路径
            save_result: 是否保存解析结果

        Returns:
            标准化解析结果字典
        """
        pdf_path = Path(pdf_path).expanduser().resolve()

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在：{pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"输入文件不是 PDF：{pdf_path}")

        logger.info("开始解析 PDF: %s", pdf_path)

        doc_output_dir = self.output_dir / pdf_path.stem
        doc_output_dir.mkdir(parents=True, exist_ok=True)

        self._run_mineru_cli(pdf_path, self.output_dir)

        json_path = self._find_mineru_json(doc_output_dir, pdf_path.stem)
        logger.info("找到 MinerU JSON 输出: %s", json_path)

        with open(json_path, "r", encoding="utf-8") as f:
            mineru_result = json.load(f)

        parsed_result = self._convert_mineru_output(
            result=mineru_result,
            pdf_path=pdf_path,
            mineru_json_path=json_path,
            doc_output_dir=doc_output_dir
        )

        if save_result:
            self._save_result(parsed_result, pdf_path.stem)

        logger.info("PDF 解析完成: %s", pdf_path.name)
        return parsed_result

    def _run_mineru_cli(self, pdf_path: Path, output_dir: Path) -> None:
        """
        同步调用 MinerU CLI。

        这里兼容两类命令：
        1. mineru
        2. magic-pdf

        如果你本地 MinerU 版本的参数不同，只需要改这里。
        """
        if self.mineru_cmd == "mineru":
            cmd = [
                "mineru",
                "-p", str(pdf_path),
                "-o", str(output_dir),
                "-m", "auto",
                "-b", "pipeline",
                "-l", self.language,
            ]
        elif self.mineru_cmd == "magic-pdf":
            cmd = [
                "magic-pdf",
                "-p", str(pdf_path),
                "-o", str(output_dir),
                "-m", "auto",
                "-b", "pipeline",
                "-l", self.language,
            ]
        else:
            raise RuntimeError(f"不支持的 MinerU 命令: {self.mineru_cmd}")

        logger.info("执行命令: %s", " ".join(cmd))

        try:
            completed = subprocess.run(
                cmd,
                check=True,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            if completed.stderr:
                logger.warning("MinerU stderr:\n%s", completed.stderr)

        except subprocess.CalledProcessError as e:
            logger.error("MinerU 执行失败。")
            logger.error("returncode: %s", e.returncode)
            logger.error("stderr:\n%s", e.stderr)
            raise RuntimeError(
                "MinerU CLI 执行失败，请检查命令参数、模型下载、CUDA/CPU 环境或 PDF 文件。"
            ) from e

    def _find_mineru_json(self, output_dir: Path, doc_id: str) -> Path:
        """
        自动查找 MinerU 输出的 JSON 文件。

        优先级：
        1. middle_json
        2. 与 PDF 同名的 json
        3. 其他 json
        """
        json_files = list(output_dir.rglob("*.json"))

        if not json_files:
            raise FileNotFoundError(
                f"MinerU 未生成 JSON 文件，输出目录：{output_dir}"
            )

        def score(path: Path) -> int:
            name = path.name.lower()
            full = str(path).lower()

            if "middle" in name or "middle_json" in full:
                return 100

            if path.stem == doc_id:
                return 90

            if "content" in name:
                return 80

            if "model" in name:
                return 10

            return 50

        json_files = sorted(json_files, key=score, reverse=True)
        return json_files[0]

    def _convert_mineru_output(
        self,
        result: Dict[str, Any],
        pdf_path: Path,
        mineru_json_path: Path,
        doc_output_dir: Path
    ) -> Dict[str, Any]:
        """
        转换 MinerU 输出为标准格式。

        兼容两类结构：
        1. result["pdf_info"]：MinerU middle_json 常见结构。
        2. result["pages"]：原代码假设的结构。
        """
        parsed_result = {
            "document_id": pdf_path.stem,
            "total_pages": 0,
            "text_chunks": [],
            "image_chunks": [],
            "table_chunks": [],
            "metadata": {
                "parser": "mineru",
                "pdf_path": str(pdf_path),
                "mineru_json_path": str(mineru_json_path),
                "doc_output_dir": str(doc_output_dir),
                "parse_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        }

        if "pdf_info" in result:
            # MinerU 图片存放在 middle_json 同级的 images/ 目录下
            images_dir = str(mineru_json_path.parent / "images")

            self._convert_from_pdf_info(
                result=result,
                parsed_result=parsed_result,
                images_dir=images_dir,
            )
        elif "pages" in result:
            self._convert_from_pages(
                result=result,
                parsed_result=parsed_result,
                doc_output_dir=doc_output_dir
            )
        else:
            logger.warning(
                "未知 MinerU JSON 结构，将原始 JSON 摘要写入 metadata。keys=%s",
                list(result.keys())
            )
            parsed_result["metadata"]["raw_keys"] = list(result.keys())

        return parsed_result

    def _convert_from_pdf_info(
        self,
        result: Dict[str, Any],
        parsed_result: Dict[str, Any],
        images_dir: str,
    ) -> None:
        """
        解析 MinerU middle_json 风格结构。

        Args:
            result: MinerU 中间结果
            parsed_result: 输出用的标准化结果字典
            images_dir: MinerU 图片存放目录（middle_json 同级 images/）
        """
        pages = result.get("pdf_info", [])
        parsed_result["total_pages"] = len(pages)

        for page in pages:
            page_num = (
                page.get("page_idx")
                if page.get("page_idx") is not None
                else page.get("page_num", 0)
            )

            blocks = (
                page.get("para_blocks")
                or page.get("blocks")
                or page.get("preproc_blocks")
                or []
            )

            for block_idx, block in enumerate(blocks):
                block_type = str(block.get("type", "text")).lower()
                bbox = block.get("bbox")

                if self._is_table_block(block_type, block):
                    table_text = self._extract_text_from_block(block)
                    table_text = table_text or self._extract_table_body(block)
                    table_text = table_text.strip()

                    if table_text:
                        chunk = TableChunk(
                            table_content=table_text,
                            page_num=page_num,
                            bbox=bbox,
                            table_format="markdown_or_html",
                            metadata={
                                "block_idx": block_idx,
                                "raw_type": block_type,
                            }
                        )
                        parsed_result["table_chunks"].append(asdict(chunk))

                elif self._is_image_block(block_type, block):
                    image_path = self._resolve_image_path(block, images_dir)

                    caption = self._extract_image_caption(block)

                    chunk = ImageChunk(
                        image_path=image_path,
                        page_num=page_num,
                        bbox=bbox,
                        caption=caption,
                        metadata={
                            "block_idx": block_idx,
                            "raw_type": block_type,
                        }
                    )
                    parsed_result["image_chunks"].append(asdict(chunk))

                else:
                    text = self._extract_text_from_block(block).strip()

                    if not text:
                        continue

                    chunk = TextChunk(
                        content=text,
                        page_num=page_num,
                        bbox=bbox,
                        metadata={
                            "block_idx": block_idx,
                            "raw_type": block_type,
                        }
                    )
                    parsed_result["text_chunks"].append(asdict(chunk))

    def _convert_from_pages(
        self,
        result: Dict[str, Any],
        parsed_result: Dict[str, Any],
        doc_output_dir: Path
    ) -> None:
        """
        兼容 pages/text_blocks/images/tables 结构。
        """
        pages = result.get("pages", [])
        parsed_result["total_pages"] = len(pages)

        for page in pages:
            page_num = page.get("page_num", page.get("page_idx", 0))

            for text_block in page.get("text_blocks", []):
                content = text_block.get("text", "") or text_block.get("content", "")
                if not content.strip():
                    continue

                chunk = TextChunk(
                    content=content,
                    page_num=page_num,
                    bbox=text_block.get("bbox"),
                    metadata={
                        "font_size": text_block.get("font_size"),
                        "layout_type": text_block.get("layout_type"),
                    }
                )
                parsed_result["text_chunks"].append(asdict(chunk))

            for image_idx, image in enumerate(page.get("images", [])):
                image_path = (
                    image.get("image_path")
                    or image.get("img_path")
                    or image.get("path")
                    or ""
                )

                if image_path:
                    image_path = self._make_abs_path(image_path, doc_output_dir)

                chunk = ImageChunk(
                    image_path=image_path,
                    page_num=page_num,
                    bbox=image.get("bbox"),
                    caption=image.get("caption"),
                    metadata={
                        "image_idx": image_idx,
                        "image_type": image.get("type"),
                        "width": image.get("width"),
                        "height": image.get("height"),
                    }
                )
                parsed_result["image_chunks"].append(asdict(chunk))

            for table_idx, table in enumerate(page.get("tables", [])):
                table_content = (
                    table.get("table_body")
                    or table.get("html")
                    or table.get("markdown")
                    or self._convert_table_to_markdown(table)
                )

                if not table_content.strip():
                    continue

                chunk = TableChunk(
                    table_content=table_content,
                    page_num=page_num,
                    bbox=table.get("bbox"),
                    table_format="markdown_or_html",
                    metadata={
                        "table_idx": table_idx,
                        "rows": table.get("rows", 0),
                        "cols": table.get("cols", 0),
                    }
                )
                parsed_result["table_chunks"].append(asdict(chunk))

    def _is_table_block(self, block_type: str, block: Dict[str, Any]) -> bool:
        if "table" in block_type:
            return True

        keys = set(block.keys())
        table_keys = {"table_body", "table_caption", "html", "cells"}
        return bool(keys & table_keys)

    def _is_image_block(self, block_type: str, block: Dict[str, Any]) -> bool:
        image_types = ["image", "figure", "fig"]
        if any(t in block_type for t in image_types):
            return True

        keys = set(block.keys())
        image_keys = {"image_path", "img_path", "path", "image", "image_body"}
        return bool(keys & image_keys)

    def _extract_text_from_block(self, block: Dict[str, Any]) -> str:
        """
        从 MinerU block 中尽量抽取文本。

        兼容：
        - block["text"] / block["content"] / block["html"] 等顶层字段
        - block["lines"][...]["spans"][...]["content"]
        - 嵌套结构 block["blocks"][...] 递归提取（表格、图片 block 的常见结构）
        """
        direct_text = (
            block.get("text")
            or block.get("content")
            or block.get("table_body")
            or block.get("html")
            or block.get("markdown")
        )

        if isinstance(direct_text, str) and direct_text.strip():
            return direct_text

        texts: List[str] = []

        lines = block.get("lines", [])
        if isinstance(lines, list):
            for line in lines:
                if not isinstance(line, dict):
                    continue

                line_text = line.get("text") or line.get("content")
                if isinstance(line_text, str) and line_text.strip():
                    texts.append(line_text)
                    continue

                spans = line.get("spans", [])
                if isinstance(spans, list):
                    span_texts = []
                    for span in spans:
                        if not isinstance(span, dict):
                            continue

                        span_text = (
                            span.get("content")
                            or span.get("html")
                            or span.get("text")
                            or span.get("raw_text")
                        )
                        if isinstance(span_text, str) and span_text.strip():
                            span_texts.append(span_text)

                    if span_texts:
                        texts.append("".join(span_texts))

        # 如果顶层和 lines 都没有文本，递归提取嵌套 sub-blocks
        # 常见于 MinerU 的 table/image block：
        #   block["blocks"][0]["lines"][0]["spans"][0]["html"]
        if not texts:
            sub_blocks = block.get("blocks", [])
            if isinstance(sub_blocks, list):
                for sub in sub_blocks:
                    if isinstance(sub, dict):
                        sub_text = self._extract_text_from_block(sub)
                        if sub_text.strip():
                            texts.append(sub_text)

        return "\n".join(texts)

    def _extract_table_body(self, block: Dict[str, Any]) -> str:
        """
        从 table block 中抽取表格内容。

        兼容嵌套结构：
          block["blocks"][0]["lines"][0]["spans"][0]["html"]
        """
        for key in ["table_body", "html", "markdown", "text", "content"]:
            value = block.get(key)
            if isinstance(value, str) and value.strip():
                return value

        cells = block.get("cells")
        if isinstance(cells, list):
            return self._convert_table_to_markdown({"cells": cells})

        # 嵌套 sub-blocks 中的表格内容
        # 常见于 MinerU middle_json：
        #   block (type="table") → blocks[] → sub (type="table_body") → lines → spans → html
        sub_blocks = block.get("blocks", [])
        if isinstance(sub_blocks, list):
            for sub in sub_blocks:
                if not isinstance(sub, dict):
                    continue
                result = self._extract_table_body(sub)
                if result:
                    return result

        return ""

    def _resolve_image_path(self, block: Dict[str, Any], images_dir: str) -> str:
        """
        从 image block 中解析图片路径。

        MinerU middle_json 中 image block 的结构：
            block (type="image")
            └── blocks[]
                 ├── block (type="image_body")
                 │    └── lines[]
                 │         └── spans[]
                 │              └── span (type="image")
                 │                   └── image_path = "xxx.jpg"
                 └── block (type="image_caption")

        Args:
            block: MinerU image block
            images_dir: MinerU 图片存放目录绝对路径（middle_json 同级 images/）

        Returns:
            图片绝对路径；未找到时返回空字符串
        """
        if not self.save_images:
            return ""

        # 1. 从嵌套 spans 中查找 (MinerU middle_json 标准路径)
        filename = self._extract_image_from_spans(block)
        if filename:
            return str((Path(images_dir) / filename).resolve())

        # 2. 从 block 顶层 key 查找（兼容其他格式）
        image_path = (
            block.get("image_path")
            or block.get("img_path")
            or block.get("path")
            or block.get("image_body")
            or ""
        )

        if isinstance(image_path, dict):
            image_path = (
                image_path.get("path")
                or image_path.get("image_path")
                or image_path.get("img_path")
                or ""
            )

        if isinstance(image_path, str) and image_path.strip():
            return str((Path(images_dir) / Path(image_path).name).resolve())

        return ""

    def _extract_image_from_spans(self, block: Dict[str, Any]) -> str:
        """
        遍历 block 的嵌套 spans 结构，提取图片文件名。

        MinerU middle_json 中图片路径存放在：
            block["blocks"][i]["lines"][j]["spans"][k]["image_path"]
        其中 span["type"] == "image"。
        """
        sub_blocks = block.get("blocks", [])
        if not isinstance(sub_blocks, list):
            return ""

        for sub_block in sub_blocks:
            if not isinstance(sub_block, dict):
                continue

            lines = sub_block.get("lines", [])
            if not isinstance(lines, list):
                continue

            for line in lines:
                if not isinstance(line, dict):
                    continue

                spans = line.get("spans", [])
                if not isinstance(spans, list):
                    continue

                for span in spans:
                    if not isinstance(span, dict):
                        continue

                    if str(span.get("type", "")).lower() != "image":
                        continue

                    image_path = (
                        span.get("image_path")
                        or span.get("img_path")
                        or span.get("path")
                    )

                    if isinstance(image_path, str) and image_path.strip():
                        return image_path.strip()

        return ""

    def _extract_image_caption(self, block: Dict[str, Any]) -> str:
        """
        从 image block 中提取图片标题/说明文字。

        兼容：
        - block["caption"] / block["image_caption"] / block["title"]（顶层 key）
        - 嵌套 image_caption 子块：
            block["blocks"][n] (type="image_caption")
              → lines[0] → spans[0] → content
        """
        # 1. 尝试顶层 key
        caption = (
            block.get("caption")
            or block.get("image_caption")
            or block.get("title")
        )

        if isinstance(caption, list):
            caption = " ".join(map(str, caption))
        if isinstance(caption, str) and caption.strip():
            return caption

        # 2. 遍历嵌套子块，查找 image_caption 子块
        sub_blocks = block.get("blocks", [])
        if isinstance(sub_blocks, list):
            for sub in sub_blocks:
                if not isinstance(sub, dict):
                    continue
                if sub.get("type") != "image_caption":
                    continue

                # 从 image_caption 子块的 lines/spans 中提取文字
                for line in sub.get("lines", []):
                    if not isinstance(line, dict):
                        continue
                    for span in line.get("spans", []):
                        if not isinstance(span, dict):
                            continue
                        text = span.get("content") or span.get("text") or ""
                        if isinstance(text, str) and text.strip():
                            return text.strip()

        return ""

    def _make_abs_path(self, path_str: str, base_dir: Path) -> str:
        """
        将相对路径转为绝对路径。
        """
        path = Path(path_str)

        if path.is_absolute():
            return str(path)

        candidate = base_dir / path
        return str(candidate.resolve())

    def _convert_table_to_markdown(self, table: Dict[str, Any]) -> str:
        """
        将简单二维表格转换为 Markdown。

        对复杂合并单元格表格，MinerU 可能直接输出 HTML。
        这种情况下建议保留 HTML，不强行转 Markdown。
        """
        data = table.get("data") or table.get("cells") or []

        if not data:
            return ""

        markdown_lines = []

        for row_idx, row in enumerate(data):
            if row is None:
                continue

            if isinstance(row, dict):
                row = row.get("cells", [])

            if not isinstance(row, list):
                continue

            cells = []
            for cell in row:
                if isinstance(cell, dict):
                    cell_text = (
                        cell.get("text")
                        or cell.get("content")
                        or cell.get("value")
                        or ""
                    )
                else:
                    cell_text = "" if cell is None else str(cell)

                cells.append(cell_text.replace("\n", " ").strip())

            markdown_lines.append("| " + " | ".join(cells) + " |")

            if row_idx == 0:
                separator = "| " + " | ".join(["---"] * len(cells)) + " |"
                markdown_lines.append(separator)

        return "\n".join(markdown_lines)

    def _save_result(self, result: Dict[str, Any], doc_id: str) -> None:
        """
        保存标准化解析结果。
        """
        output_path = self.output_dir / f"{doc_id}_parsed.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info("标准化解析结果已保存: %s", output_path)

    def parse_batch(
        self,
        pdf_paths: List[str],
        save_result: bool = True,
        skip_existing: bool = True,
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        串行批量解析 PDF。

        特性：
        - 支持断点续跑：如果 xxx_parsed.json 已存在，则跳过
        - 单个 PDF 失败不会中断整个批处理
        - 保存成功、失败、跳过统计
        """
        total = len(pdf_paths)

        report = {
            "total": total,
            "success": 0,
            "failed": 0,
            "skipped": 0,
            "success_files": [],
            "failed_files": [],
            "skipped_files": [],
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": None,
        }

        logger.info("开始串行批量解析，共 %d 个 PDF", total)

        for idx, pdf_path in enumerate(pdf_paths, start=1):
            pdf_path_obj = Path(pdf_path).expanduser().resolve()
            doc_id = pdf_path_obj.stem
            parsed_json_path = self.output_dir / f"{doc_id}_parsed.json"

            logger.info("=" * 80)
            logger.info("[%d/%d] 准备解析: %s", idx, total, pdf_path_obj)

            if skip_existing and parsed_json_path.exists():
                logger.info("已存在解析结果，跳过: %s", parsed_json_path)
                report["skipped"] += 1
                report["skipped_files"].append(str(pdf_path_obj))
                continue

            try:
                result = self.parse(str(pdf_path_obj), save_result=save_result)

                report["success"] += 1
                report["success_files"].append({
                    "pdf_path": str(pdf_path_obj),
                    "document_id": result.get("document_id"),
                    "total_pages": result.get("total_pages", 0),
                    "text_chunks": len(result.get("text_chunks", [])),
                    "image_chunks": len(result.get("image_chunks", [])),
                    "table_chunks": len(result.get("table_chunks", [])),
                })

                logger.info(
                    "[%d/%d] 解析成功: %s | pages=%s text=%s image=%s table=%s",
                    idx,
                    total,
                    pdf_path_obj.name,
                    result.get("total_pages", 0),
                    len(result.get("text_chunks", [])),
                    len(result.get("image_chunks", [])),
                    len(result.get("table_chunks", [])),
                )

            except Exception as e:
                logger.exception("[%d/%d] 解析失败: %s", idx, total, pdf_path_obj)

                report["failed"] += 1
                report["failed_files"].append({
                    "pdf_path": str(pdf_path_obj),
                    "error": repr(e),
                })

        report["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

        if report_path is not None:
            report_path_obj = Path(report_path)
        else:
            report_path_obj = self.output_dir / "batch_report.json"

        with open(report_path_obj, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info("=" * 80)
        logger.info("串行批量解析完成")
        logger.info("总数: %d", report["total"])
        logger.info("成功: %d", report["success"])
        logger.info("失败: %d", report["failed"])
        logger.info("跳过: %d", report["skipped"])
        logger.info("报告已保存: %s", report_path_obj)

        return report

    def parse_batch_parallel(
        self,
        pdf_paths: List[str],
        save_result: bool = True,
        skip_existing: bool = True,
        max_workers: int = 4,
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        并行批量解析 PDF。

        适合单 GPU 显存充足场景。
        每个 worker 会调用一次 parse()，parse() 内部再启动一个 MinerU CLI 子进程。

        Args:
            pdf_paths: PDF 路径列表
            save_result: 是否保存标准化解析结果
            skip_existing: 是否跳过已经存在的 xxx_parsed.json
            max_workers: 并发数。建议从 4 开始，根据 GPU/CPU/内存/IO 再调整
            report_path: 批处理报告保存路径

        Returns:
            批处理报告
        """
        total = len(pdf_paths)

        report = {
            "total": total,
            "success": 0,
            "failed": 0,
            "skipped": 0,
            "success_files": [],
            "failed_files": [],
            "skipped_files": [],
            "max_workers": max_workers,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": None,
        }

        logger.info(
            "开始并行批量解析，共 %d 个 PDF，并发数 max_workers=%d",
            total,
            max_workers,
        )

        def parse_one(pdf_path: str) -> Dict[str, Any]:
            pdf_path_obj = Path(pdf_path).expanduser().resolve()
            doc_id = pdf_path_obj.stem
            parsed_json_path = self.output_dir / f"{doc_id}_parsed.json"

            if skip_existing and parsed_json_path.exists():
                return {
                    "status": "skipped",
                    "pdf_path": str(pdf_path_obj),
                    "reason": f"parsed json exists: {parsed_json_path}",
                }

            try:
                result = self.parse(str(pdf_path_obj), save_result=save_result)

                return {
                    "status": "success",
                    "pdf_path": str(pdf_path_obj),
                    "document_id": result.get("document_id"),
                    "total_pages": result.get("total_pages", 0),
                    "text_chunks": len(result.get("text_chunks", [])),
                    "image_chunks": len(result.get("image_chunks", [])),
                    "table_chunks": len(result.get("table_chunks", [])),
                }

            except Exception as e:
                logger.exception("解析失败: %s", pdf_path_obj)
                return {
                    "status": "failed",
                    "pdf_path": str(pdf_path_obj),
                    "error": repr(e),
                }

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_pdf = {
                executor.submit(parse_one, pdf_path): pdf_path
                for pdf_path in pdf_paths
            }

            for idx, future in enumerate(as_completed(future_to_pdf), start=1):
                pdf_path = future_to_pdf[future]

                try:
                    item = future.result()
                except Exception as e:
                    logger.exception("任务级异常: %s", pdf_path)
                    item = {
                        "status": "failed",
                        "pdf_path": str(pdf_path),
                        "error": repr(e),
                    }

                status = item.get("status")

                if status == "success":
                    report["success"] += 1
                    report["success_files"].append(item)

                    logger.info(
                        "[%d/%d] 成功: %s | pages=%s text=%s image=%s table=%s",
                        idx,
                        total,
                        Path(item["pdf_path"]).name,
                        item.get("total_pages", 0),
                        item.get("text_chunks", 0),
                        item.get("image_chunks", 0),
                        item.get("table_chunks", 0),
                    )

                elif status == "skipped":
                    report["skipped"] += 1
                    report["skipped_files"].append(item)

                    logger.info(
                        "[%d/%d] 跳过: %s",
                        idx,
                        total,
                        Path(item["pdf_path"]).name,
                    )

                else:
                    report["failed"] += 1
                    report["failed_files"].append(item)

                    logger.error(
                        "[%d/%d] 失败: %s | error=%s",
                        idx,
                        total,
                        Path(item["pdf_path"]).name,
                        item.get("error"),
                    )

        report["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

        if report_path is not None:
            report_path_obj = Path(report_path)
        else:
            report_path_obj = self.output_dir / "batch_report_parallel.json"

        with open(report_path_obj, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info("=" * 80)
        logger.info("并行批量解析完成")
        logger.info("总数: %d", report["total"])
        logger.info("成功: %d", report["success"])
        logger.info("失败: %d", report["failed"])
        logger.info("跳过: %d", report["skipped"])
        logger.info("并发数: %d", report["max_workers"])
        logger.info("报告已保存: %s", report_path_obj)

        return report


def collect_pdf_files(input_dirs: List[str]) -> List[str]:
    """
    从多个目录递归收集 PDF 文件。
    """
    pdf_files = []

    for input_dir in input_dirs:
        input_path = Path(input_dir).expanduser().resolve()

        if not input_path.exists():
            logger.warning("输入目录不存在，跳过: %s", input_path)
            continue

        files = sorted(input_path.rglob("*.pdf"))
        logger.info("目录 %s 找到 %d 个 PDF", input_path, len(files))

        pdf_files.extend([str(p) for p in files])

    pdf_files = sorted(set(pdf_files))

    return pdf_files


def load_failed_files(report_path: str) -> List[str]:
    """
    从批处理报告中读取失败文件列表，用于后续单独重跑失败样本。
    """
    report_path_obj = Path(report_path).expanduser().resolve()

    if not report_path_obj.exists():
        raise FileNotFoundError(f"报告文件不存在: {report_path_obj}")

    with open(report_path_obj, "r", encoding="utf-8") as f:
        report = json.load(f)

    failed_files = report.get("failed_files", [])

    result = []
    for item in failed_files:
        if isinstance(item, dict) and "pdf_path" in item:
            result.append(item["pdf_path"])
        elif isinstance(item, str):
            result.append(item)

    return result


if __name__ == "__main__":
    parser = PDFParser(
        output_dir="./data/parsed",
        save_images=True,
        language="ch"
    )

    input_dirs = [
        "./data/train/documents",
        "./data/test/documents",
    ]

    pdf_files = collect_pdf_files(input_dirs)

    print("=" * 80)
    print(f"共发现 PDF 文件数量: {len(pdf_files)}")
    print("=" * 80)

    if not pdf_files:
        raise RuntimeError(
            "未发现任何 PDF 文件，请检查 data/train/documents 和 data/test/documents 路径。"
        )

    report = parser.parse_batch_parallel(
        pdf_paths=pdf_files,
        save_result=True,
        skip_existing=True,
        max_workers=16,
        report_path="./data/parsed/batch_report_parallel.json",
    )

    print("=" * 80)
    print("并行批量解析完成")
    print(f"总数: {report['total']}")
    print(f"成功: {report['success']}")
    print(f"失败: {report['failed']}")
    print(f"跳过: {report['skipped']}")
    print(f"并发数: {report['max_workers']}")
    print("报告路径: ./data/parsed/batch_report_parallel.json")
    print("=" * 80)

    if report["failed_files"]:
        print("\n失败文件示例:")
        for item in report["failed_files"][:10]:
            print(item["pdf_path"])
            print("error:", item.get("error"))
            print("-" * 60)