"""
语义边界 + block 聚合分块模块。

以 MinerU 已解析好的 block（text / title / image / table）为最小单位，
保持其原始阅读顺序，在 title 块标记的章节边界处切分，在 block 边界处
控制长度阈值（不截断语义单元，不产生重叠）。

图片和表格 block 归属于当前章节的文本 chunk（通过 images、tables 字段
关联），同时保留为独立 chunk 以支持按模态分别 embedding。

# 处理全部文档
python src/embedding/chunker.py

# 单文档
python src/embedding/chunker.py --doc-id CN1006163B

# 自定义目录
python src/embedding/chunker.py --parsed-dir ./data/parsed --output-dir ./data/chunks
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 分块参数
# ---------------------------------------------------------------------------
MAX_CHARS = 800      # 单个 chunk 文本内容长度上限，超过则在 block 边界切分
MIN_TEXT_CHARS = 50  # 过短文本块（如发明名称）不独立成 chunk，合并到下一段


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class ChunkConfig:
    """分块参数配置"""
    max_chars: int = MAX_CHARS
    min_text_chars: int = MIN_TEXT_CHARS
    first_page_as_header: bool = True  # 将第一页文本合并为独立"首页信息" chunk


@dataclass
class UnifiedBlock:
    """统一的 block 表示，聚合 text / image / table 三类。"""
    block_type: str          # "text" | "title" | "image" | "table"
    page_num: int
    block_idx: int           # MinerU 原始 block 序号
    content: str             # 文本内容（text/title）或图片/表格的文本表示
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """单个文本 chunk。图片/表格作为关联资源，不嵌入 content。"""
    chunk_id: str
    content: str                                      # 合并后的纯文本
    chunk_type: str = "text"                          # "text" | "image" | "table"
    section: str = ""                                 # 所属章节标题
    page_range: Tuple[int, int] = (0, 0)              # [start_page, end_page]
    # 关联的多模态资源
    images: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ChunkedDoc:
    """分块后的文档"""
    doc_id: str
    total_chunks: int = 0
    chunks: List[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# block 预处理
# ---------------------------------------------------------------------------

def _merge_blocks(parsed: dict) -> List[UnifiedBlock]:
    """将 _parsed.json 中的 text/image/table chunks 合并为统一的 block 列表，
    保持 MinerU 原始 page_num + block_idx 顺序。

    Args:
        parsed: _parsed.json 加载后的字典

    Returns:
        按原始阅读顺序排列的 UnifiedBlock 列表
    """
    blocks: List[UnifiedBlock] = []

    for tc in parsed.get("text_chunks", []):
        rt = tc.get("metadata", {}).get("raw_type", "text")
        blocks.append(UnifiedBlock(
            block_type="title" if rt == "title" else "text",
            page_num=tc["page_num"],
            block_idx=tc.get("metadata", {}).get("block_idx", 0),
            content=tc["content"],
            metadata={"raw_type": rt},
        ))

    for ic in parsed.get("image_chunks", []):
        bi = ic.get("metadata", {}).get("block_idx", 0)
        blocks.append(UnifiedBlock(
            block_type="image",
            page_num=ic["page_num"],
            block_idx=bi,
            content=ic.get("caption", ""),
            metadata={
                "image_path": ic.get("image_path", ""),
                "bbox": ic.get("bbox"),
                "caption": ic.get("caption", ""),
            },
        ))

    for tc in parsed.get("table_chunks", []):
        bi = tc.get("metadata", {}).get("block_idx", 0)
        blocks.append(UnifiedBlock(
            block_type="table",
            page_num=tc["page_num"],
            block_idx=bi,
            content=tc.get("table_content", ""),
            metadata={
                "table_content": tc.get("table_content", ""),
                "table_format": tc.get("table_format", "markdown"),
                "bbox": tc.get("bbox"),
            },
        ))

    blocks.sort(key=lambda b: (b.page_num, b.block_idx))
    return blocks


# ---------------------------------------------------------------------------
# 核心算法
# ---------------------------------------------------------------------------

@dataclass
class _Group:
    """构建中的一个 chunk 分组。

    累积同 section 的连续 text blocks 及关联的 image/table blocks。
    """
    section: str
    text_parts: List[str] = field(default_factory=list)
    images: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    start_page: int = 0
    end_page: int = 0

    @property
    def char_count(self) -> int:
        return sum(len(p) for p in self.text_parts)

    def has_text(self) -> bool:
        return bool(self.text_parts)


def _settle_group(group: _Group, doc_id: str, chunk_idx: int) -> Chunk:
    """将一个构建中的分组转为最终 Chunk。"""
    start = group.start_page
    end = group.end_page
    # 兜底：如果没有任何 text 设置过 page，用 0
    if start == 0 and end == 0:
        start = end = 0
    return Chunk(
        chunk_id=f"{doc_id}_{chunk_idx}",
        content="\n".join(group.text_parts),
        section=group.section,
        page_range=(start, end),
        images=group.images.copy(),
        tables=group.tables.copy(),
    )


def _split_long_block(text: str, max_chars: int) -> List[str]:
    """将单个超长 text block 在句子边界处切分。

    优先按句号、分号、换行切分；若无合适边界则在 max_chars 处强制切分。

    Args:
        text: 待切分文本
        max_chars: 每个片段最大长度

    Returns:
        切分后的文本片段列表
    """
    parts: List[str] = []
    remaining = text

    while len(remaining) > max_chars:
        # 在 max_chars 范围内找最近的句子边界
        window = remaining[:max_chars]
        # 从后往前找分隔符
        cut = -1
        for sep in ["\n", "。", "；", "；", ".", ";"]:
            pos = window.rfind(sep)
            if pos > cut:
                cut = pos
        if cut < max_chars * 0.3:
            # 没有合适的边界，强制在 max_chars 处切分
            cut = max_chars
        else:
            cut = cut + 1  # 包含分隔符

        parts.append(remaining[:cut])
        remaining = remaining[cut:].lstrip()

    if remaining:
        parts.append(remaining)
    return parts


def chunk_document(parsed: dict, config: Optional[ChunkConfig] = None) -> ChunkedDoc:
    """对单个已解析文档执行语义边界 + block 聚合分块。

    核心逻辑：
      1. 合并 text/image/table chunks 为统一 block 列表，保持 MinerU 顺序。
      2. 遍历 block：
         - title → 标记新 section；前一组若有意义内容 (>min_text_chars) 则结算，
           否则合并到下一 section（避免孤立的超短 chunk）
         - text → 追加到当前组；若组内累计超长则在 block 边界结算；
           若单个 block 超长则在句子边界切分为多个独立 chunk
         - image / table → 链接到当前组，同时保留为独立 chunk
      3. 无重叠、不截断 block。

    Args:
        parsed: _parsed.json 加载后的字典
        config: 分块参数，为 None 时使用默认值

    Returns:
        ChunkedDoc 对象
    """
    if config is None:
        config = ChunkConfig()

    doc_id = parsed.get("document_id", "")
    blocks = _merge_blocks(parsed)

    result = ChunkedDoc(doc_id=doc_id)
    chunk_idx = 0

    # 首页特殊处理：找出最小页码（通常为 0）
    first_page = min((b.page_num for b in blocks), default=0)
    first_page_settled = False

    # 当前分组状态
    current = _Group(section="")

    for blk in blocks:
        # ── 首页特殊处理：跳过 title 边界切分，所有文本合并为一个 chunk ──
        if config.first_page_as_header and blk.page_num == first_page:
            if blk.block_type in ("title", "text"):
                current.text_parts.append(blk.content)
                if current.start_page == 0 and current.end_page == 0:
                    current.start_page = blk.page_num
                current.end_page = blk.page_num
                continue
            elif blk.block_type == "image":
                current.images.append({
                    "chunk_id": f"{doc_id}_{chunk_idx}",
                    "image_path": blk.metadata.get("image_path", ""),
                    "caption": blk.metadata.get("caption", ""),
                    "page_num": blk.page_num,
                    "bbox": blk.metadata.get("bbox"),
                })
                result.chunks.append(Chunk(
                    chunk_id=f"{doc_id}_{chunk_idx}",
                    content=blk.metadata.get("caption", ""),
                    chunk_type="image",
                    section=current.section,
                    page_range=(blk.page_num, blk.page_num),
                    images=[blk.metadata],
                ))
                chunk_idx += 1
                continue
            elif blk.block_type == "table":
                current.tables.append({
                    "chunk_id": f"{doc_id}_{chunk_idx}",
                    "table_content": blk.metadata.get("table_content", ""),
                    "table_format": blk.metadata.get("table_format", "markdown"),
                    "page_num": blk.page_num,
                    "bbox": blk.metadata.get("bbox"),
                })
                result.chunks.append(Chunk(
                    chunk_id=f"{doc_id}_{chunk_idx}",
                    content=blk.metadata.get("table_content", ""),
                    chunk_type="table",
                    section=current.section,
                    page_range=(blk.page_num, blk.page_num),
                    tables=[blk.metadata],
                ))
                chunk_idx += 1
                continue

        # ── 离开首页时结算首页 chunk ──
        if not first_page_settled and config.first_page_as_header and current.has_text():
            current.section = "首页信息"
            result.chunks.append(_settle_group(current, doc_id, chunk_idx))
            chunk_idx += 1
            current = _Group(section="")
            first_page_settled = True

        if blk.block_type == "title":
            # 标题是语义边界
            if current.has_text():
                if current.char_count > config.min_text_chars:
                    # 有意义的内容 → 结算当前组，开启新 section
                    result.chunks.append(_settle_group(current, doc_id, chunk_idx))
                    chunk_idx += 1
                    current = _Group(
                        section=blk.content,
                        start_page=blk.page_num,
                        end_page=blk.page_num,
                    )
                else:
                    # 内容过短（如孤立的发明名称），合并到下一 section
                    current.section = blk.content
                    current.end_page = max(current.end_page, blk.page_num)
            else:
                current.section = blk.content
                if current.start_page == 0:
                    current.start_page = blk.page_num
                current.end_page = max(current.end_page, blk.page_num)
            continue

        if blk.block_type == "text":
            # 单个 block 超过上限 → 在句子边界切分，每段独立成 chunk
            if len(blk.content) > config.max_chars:
                if current.has_text():
                    result.chunks.append(_settle_group(current, doc_id, chunk_idx))
                    chunk_idx += 1
                section = current.section
                parts = _split_long_block(blk.content, config.max_chars)
                for part in parts:
                    g = _Group(
                        section=section,
                        text_parts=[part],
                        start_page=blk.page_num,
                        end_page=blk.page_num,
                    )
                    result.chunks.append(_settle_group(g, doc_id, chunk_idx))
                    chunk_idx += 1
                # 重置当前组，继承 section
                current = _Group(section=section)
                continue

            # 组内已有内容且追加后会超长 → 在 block 边界处结算
            if current.has_text() and current.char_count + len(blk.content) > config.max_chars:
                result.chunks.append(_settle_group(current, doc_id, chunk_idx))
                chunk_idx += 1
                current = _Group(
                    section=current.section,
                    text_parts=[blk.content],
                    start_page=blk.page_num,
                    end_page=blk.page_num,
                )
            else:
                current.text_parts.append(blk.content)
                if current.start_page == 0 and current.end_page == 0:
                    current.start_page = blk.page_num
                current.end_page = blk.page_num
            continue

        if blk.block_type == "image":
            current.images.append({
                "chunk_id": f"{doc_id}_{chunk_idx}",
                "image_path": blk.metadata.get("image_path", ""),
                "caption": blk.metadata.get("caption", ""),
                "page_num": blk.page_num,
                "bbox": blk.metadata.get("bbox"),
            })
            # 同时生成独立的 image chunk（用于多模态 embedding）
            result.chunks.append(Chunk(
                chunk_id=f"{doc_id}_{chunk_idx}",
                content=blk.metadata.get("caption", ""),
                chunk_type="image",
                section=current.section,
                page_range=(blk.page_num, blk.page_num),
                images=[blk.metadata],
            ))
            chunk_idx += 1
            continue

        if blk.block_type == "table":
            current.tables.append({
                "chunk_id": f"{doc_id}_{chunk_idx}",
                "table_content": blk.metadata.get("table_content", ""),
                "table_format": blk.metadata.get("table_format", "markdown"),
                "page_num": blk.page_num,
                "bbox": blk.metadata.get("bbox"),
            })
            # 同时生成独立的 table chunk（用于多模态/表格 embedding）
            result.chunks.append(Chunk(
                chunk_id=f"{doc_id}_{chunk_idx}",
                content=blk.metadata.get("table_content", ""),
                chunk_type="table",
                section=current.section,
                page_range=(blk.page_num, blk.page_num),
                tables=[blk.metadata],
            ))
            chunk_idx += 1
            continue

    # 最后的分组兜底：仅结算有实际内容的组
    if current.has_text() and current.char_count > config.min_text_chars:
        # 单页文档兜底：第一页从未离开，首页信息尚未结算
        if config.first_page_as_header and not first_page_settled:
            current.section = "首页信息"
        result.chunks.append(_settle_group(current, doc_id, chunk_idx))

    result.total_chunks = len(result.chunks)
    return result


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------
# 用法:
#   python src/embedding/chunker.py                              # 处理全部
#   python src/embedding/chunker.py --doc-id CN100542713C        # 单文档
#   python src/embedding/chunker.py --parsed-dir ./data/parsed --output-dir ./data/chunks

def _load_parsed_files(parsed_dir: Path, doc_id: Optional[str] = None) -> List[Path]:
    """收集待处理的 _parsed.json 文件。"""
    if doc_id:
        path = parsed_dir / f"{doc_id}_parsed.json"
        if not path.exists():
            raise FileNotFoundError(f"文档不存在: {path}")
        return [path]
    files = sorted(parsed_dir.glob("*_parsed.json"))
    if not files:
        raise FileNotFoundError(f"在 {parsed_dir} 中未找到 *_parsed.json 文件")
    return files


def _collect_stats(all_docs: List[ChunkedDoc]) -> Dict:
    """汇总所有文档的分块统计信息。"""
    total_chunks = 0
    total_text = 0
    total_image = 0
    total_table = 0
    chunk_lengths: List[int] = []
    sections: List[str] = []

    for doc in all_docs:
        total_chunks += doc.total_chunks
        for c in doc.chunks:
            if c.chunk_type == "text":
                total_text += 1
                chunk_lengths.append(len(c.content))
                sections.append(c.section)
            elif c.chunk_type == "image":
                total_image += 1
            elif c.chunk_type == "table":
                total_table += 1

    non_empty_sections = sum(1 for s in sections if s)
    return {
        "total_docs": len(all_docs),
        "total_chunks": total_chunks,
        "text_chunks": total_text,
        "image_chunks": total_image,
        "table_chunks": total_table,
        "avg_text_chars": sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0,
        "min_text_chars": min(chunk_lengths) if chunk_lengths else 0,
        "max_text_chars": max(chunk_lengths) if chunk_lengths else 0,
        "section_coverage": non_empty_sections / len(sections) if sections else 0,
    }


def _print_stats(stats: Dict) -> None:
    """打印统计信息到终端。"""
    print(f"\n{'='*60}")
    print("分块完成统计")
    print(f"{'='*60}")
    print(f"  文档总数:          {stats['total_docs']}")
    print(f"  chunk 总数:        {stats['total_chunks']}")
    print(f"    - 文本 chunk:    {stats['text_chunks']}")
    print(f"    - 图片 chunk:    {stats['image_chunks']}")
    print(f"    - 表格 chunk:    {stats['table_chunks']}")
    print(f"  文本 chunk 平均长度: {stats['avg_text_chars']:.0f} 字符")
    print(f"  文本 chunk 最小长度: {stats['min_text_chars']} 字符")
    print(f"  文本 chunk 最大长度: {stats['max_text_chars']} 字符")
    print(f"  section 覆盖率:     {stats['section_coverage']:.1%}")
    print(f"\n  分块参数:")
    print(f"    MAX_CHARS = {MAX_CHARS}")
    print(f"{'='*60}")


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="将 MinerU block 按语义边界聚合为适合向量化的 chunk",
    )
    arg_parser.add_argument(
        "--parsed-dir",
        default="./data/parsed",
        help="解析结果目录（默认 ./data/parsed）",
    )
    arg_parser.add_argument(
        "--output-dir",
        default="./data/chunks",
        help="分块输出目录（默认 ./data/chunks）",
    )
    arg_parser.add_argument(
        "--doc-id",
        default=None,
        help="仅处理指定文档 ID（如 CN100542713C），不传则处理全部",
    )
    args = arg_parser.parse_args()

    parsed_dir = Path(args.parsed_dir).expanduser().resolve()
    if not parsed_dir.exists():
        raise FileNotFoundError(f"解析目录不存在: {parsed_dir}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = _load_parsed_files(parsed_dir, args.doc_id)
    print(f"待处理文档数: {len(files)}")

    config = ChunkConfig()
    all_docs: List[ChunkedDoc] = []

    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            parsed = json.load(f)

        result = chunk_document(parsed, config)

        output_path = output_dir / f"{result.doc_id}_chunks.json"
        output_data = {
            "doc_id": result.doc_id,
            "total_chunks": result.total_chunks,
            "chunks": [
                {k: v for k, v in c.__dict__.items()}
                for c in result.chunks
            ],
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        all_docs.append(result)

        text_cnt = sum(1 for c in result.chunks if c.chunk_type == "text")
        img_cnt = sum(1 for c in result.chunks if c.chunk_type == "image")
        tbl_cnt = sum(1 for c in result.chunks if c.chunk_type == "table")
        print(f"  {result.doc_id}: text={text_cnt} img={img_cnt} tbl={tbl_cnt} → "
              f"{result.total_chunks} chunks")

    stats = _collect_stats(all_docs)
    _print_stats(stats)


if __name__ == "__main__":
    main()
