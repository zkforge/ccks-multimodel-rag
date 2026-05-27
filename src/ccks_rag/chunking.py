"""MinerU 解析结果到检索 chunk 的转换逻辑。

负责按页和文本块生成稳定 chunk_id，并维护本地 JSONL chunk store。
这些 chunk 是 dense、BM25 和 reranker 的共同输入边界。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.mineru_reader import PageBlock, read_mineru_pages


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    split: str
    document: str
    page: int
    chunk_type: str
    text: str
    block_id: str | None = None

    def asdict(self) -> dict[str, Any]:
        return asdict(self)


def build_document_chunks(config: dict[str, Any], split: str, document: str) -> list[Chunk]:
    mineru_dir = Path(config["mineru"]["output_root"]) / split / document
    pages = read_mineru_pages(mineru_dir)
    chunks: list[Chunk] = []
    min_block_chars = int(config.get("chunks", {}).get("min_block_chars", 10))

    for page in sorted(pages):
        blocks = pages[page]
        page_text = "\n".join(block.text for block in blocks if block.text).strip()
        if page_text:
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(split, document, page, "page_text", 0),
                    split=split,
                    document=document,
                    page=page,
                    chunk_type="page_text",
                    text=page_text,
                )
            )
        for index, block in enumerate(blocks):
            text = block.text.strip()
            if len(text) < min_block_chars:
                continue
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(split, document, page, "block_text", index),
                    split=split,
                    document=document,
                    page=page,
                    chunk_type="block_text",
                    text=text,
                    block_id=block.block_id,
                )
            )
    return chunks


def make_chunk_id(split: str, document: str, page: int, chunk_type: str, index: int) -> str:
    safe_document = document.replace("/", "_").replace("\\", "_")
    return f"{split}:{safe_document}:p{page:04d}:{chunk_type}:{index:04d}"


def upsert_chunks(path: str | Path, chunks: list[Chunk]) -> list[dict[str, Any]]:
    chunk_path = Path(path)
    existing = read_jsonl(chunk_path) if chunk_path.exists() else []
    replaced_keys = {(chunk.split, chunk.document) for chunk in chunks}
    kept = [row for row in existing if (str(row["split"]), str(row["document"])) not in replaced_keys]
    merged = kept + [chunk.asdict() for chunk in chunks]
    write_jsonl(chunk_path, merged)
    return merged


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    chunk_path = Path(path)
    return read_jsonl(chunk_path) if chunk_path.exists() else []


def get_chunk_by_id(path: str | Path, chunk_id: str) -> dict[str, Any]:
    for chunk in load_chunks(path):
        if chunk.get("chunk_id") == chunk_id:
            return chunk
    raise KeyError(f"chunk_id 不存在: {chunk_id}")


def chunks_from_pages(split: str, document: str, pages: dict[int, list[PageBlock]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, blocks in sorted(pages.items()):
        text = "\n".join(block.text for block in blocks).strip()
        if text:
            chunks.append(Chunk(make_chunk_id(split, document, page, "page_text", 0), split, document, page, "page_text", text))
    return chunks
