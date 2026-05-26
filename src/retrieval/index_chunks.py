"""
将 chunk 批量向量化并入库 Milvus。

遍历 ``data/chunks/*_chunks.json``，按模态（text / image / table）分批
编码后插入 Milvus Collection。

用法::

    # 完整入库（创建 Collection + 插入 + 构建索引）
    python src/retrieval/index_chunks.py

    # 仅重建索引（Collection 已存在且有数据）
    python src/retrieval/index_chunks.py --build-index-only

    # 自定义参数
    python src/retrieval/index_chunks.py --batch-size 32 --insert-batch-size 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

# 确保项目根在 sys.path 中，支持直接 python xxx.py 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.embedding.embedder import Embedder
from src.retrieval.milvus_client import DEFAULT_MILVUS_URI, MilvusStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 全局参数
# ---------------------------------------------------------------------------

CHUNKS_DIR = Path("data/chunks")
COLLECTION_NAME = "mmrag_chunks"
DEFAULT_ENCODE_BATCH = 128           # text/table 每次 encode 的条数
DEFAULT_IMAGE_ENCODE_BATCH = 1      # image 每次 encode 的条数（显存占用更大，需更小）
DEFAULT_INSERT_BATCH = 1000         # 每次 insert 的条数


# ---------------------------------------------------------------------------
# 核心流程
# ---------------------------------------------------------------------------

def load_all_chunks(chunks_dir: Path) -> list[dict]:
    """加载所有 chunk 文件，返回扁平化的 chunk 字典列表。

    Args:
        chunks_dir: chunk JSON 文件的目录。

    Returns:
        chunk 字典列表，每个 dict 包含 id/doc_id/chunk_type/... 等字段。
    """
    chunk_files = sorted(chunks_dir.glob("*_chunks.json"))
    logger.info("发现 %d 个 chunk 文件", len(chunk_files))

    all_chunks: list[dict] = []
    stats = {"text": 0, "image": 0, "table": 0}

    for fp in chunk_files:
        doc = json.loads(fp.read_text(encoding="utf-8"))
        doc_id = doc["doc_id"]
        for chunk in doc["chunks"]:
            chunk["chunk_id"] = chunk.get("chunk_id", f"{doc_id}_{len(all_chunks)}")
            chunk["doc_id"] = doc_id
            chunk_type = chunk.get("chunk_type", "text")
            stats[chunk_type] = stats.get(chunk_type, 0) + 1
            all_chunks.append(chunk)

    logger.info("加载完成: text=%d, image=%d, table=%d, 合计=%d",
                stats["text"], stats["image"], stats["table"], len(all_chunks))
    return all_chunks


def group_chunks_by_type(chunks: list[dict]) -> dict[str, list[dict]]:
    """按 chunk_type 分组。"""
    groups: dict[str, list[dict]] = {"text": [], "image": [], "table": []}
    for chunk in chunks:
        chunk_type = chunk.get("chunk_type", "text")
        if chunk_type not in groups:
            chunk_type = "text"
        groups[chunk_type].append(chunk)
    return groups


def prepare_insert_data(
    chunk: dict,
    embedding: list[float],
) -> dict:
    """将单个 chunk + embedding 转为 Milvus 插入格式。

    Args:
        chunk: 原始 chunk 字典。
        embedding: 向量列表。

    Returns:
        Milvus insert 数据字典。
    """
    page_range = chunk.get("page_range", [0, 0])
    image_path = ""
    if chunk.get("chunk_type") == "image" and chunk.get("images"):
        image_path = chunk["images"][0].get("image_path", "")

    return {
        "id": chunk["chunk_id"],
        "doc_id": chunk.get("doc_id", ""),
        "chunk_type": chunk.get("chunk_type", "text"),
        "section": chunk.get("section", ""),
        "page_start": page_range[0] if len(page_range) > 0 else 0,
        "page_end": page_range[1] if len(page_range) > 1 else 0,
        "content": chunk.get("content", "")[:4096],    # 截断到 max_length
        "image_path": image_path[:512],
        "vector": embedding,
    }


def index_all(
    chunks_dir: Path = CHUNKS_DIR,
    milvus_uri: str = DEFAULT_MILVUS_URI,
    encode_batch_size: int = DEFAULT_ENCODE_BATCH,
    image_encode_batch_size: int = DEFAULT_IMAGE_ENCODE_BATCH,
    insert_batch_size: int = DEFAULT_INSERT_BATCH,
    build_index_after: bool = True,
    reindex: bool = False,
    chunk_types: list[str] | None = None,
) -> None:
    """执行完整入库流程。

    Args:
        milvus_uri: Milvus Lite 本地 db 文件路径，或远程 Milvus 服务 URI。
        reindex: 清空现有 Collection 重新入库。
        chunk_types: 只处理指定类型的 chunk（如 ["image", "table"]），None 表示全部。
    """
    start_time = time.time()

    # 1. 加载数据
    all_chunks = load_all_chunks(chunks_dir)
    if not all_chunks:
        logger.warning("没有找到 chunk 文件，退出")
        return

    # 2. 初始化 Embedder 和 Milvus
    logger.info("初始化 Embedder ...")
    embedder = Embedder(batch_size=encode_batch_size)

    logger.info("连接 Milvus ...")
    store = MilvusStore(uri=milvus_uri)
    store.create_collection(drop_existing=reindex)

    # 3. 按模态分组
    groups = group_chunks_by_type(all_chunks)

    # 如果指定了 chunk_types，只处理指定的类型
    if chunk_types:
        groups = {k: v for k, v in groups.items() if k in chunk_types}
        logger.info("仅处理 chunk 类型: %s", chunk_types)

    target_total = sum(len(chunks) for chunks in groups.values())

    # 4. 分批编码 + 插入
    total_inserted = 0

    for chunk_type, chunks in groups.items():
        if not chunks:
            continue

        logger.info("处理 %s chunk: %d 条", chunk_type, len(chunks))

        # image 编码显存占用大，使用更小的 batch_size
        if chunk_type == "image":
            current_batch_size = image_encode_batch_size
        else:
            current_batch_size = encode_batch_size

        # 分批编码
        for batch_start in range(0, len(chunks), current_batch_size):
            batch = chunks[batch_start:batch_start + current_batch_size]
            batch_num = batch_start // current_batch_size + 1
            total_batches = (len(chunks) + current_batch_size - 1) // current_batch_size

            logger.info("  编码 [%s] 批次 %d/%d (%d 条)", chunk_type, batch_num, total_batches, len(batch))

            embeddings, _ = embedder.encode_chunks(batch, show_progress=False)

            # 构造插入数据并积累
            insert_data: list[dict] = []
            for chunk, emb in zip(batch, embeddings):
                insert_data.append(prepare_insert_data(chunk, emb.tolist()))

            # 分批插入（按 insert_batch_size）
            for i in range(0, len(insert_data), insert_batch_size):
                sub_batch = insert_data[i:i + insert_batch_size]
                store.insert(sub_batch)
                total_inserted += len(sub_batch)

            logger.info("  已累计入库: %d/%d 条", total_inserted, target_total)

        # 处理完当前模态后清空 CUDA 缓存，避免跨模态编码时显存碎片导致 OOM
        torch.cuda.empty_cache()
        logger.info("  CUDA 缓存已清理，释放显存碎片")

    # 5. 构建索引
    if build_index_after:
        logger.info("构建 HNSW 索引 ...")
        store.build_index()

    # 6. 输出统计
    elapsed = time.time() - start_time
    stats = store.get_stats()
    logger.info("=== 入库完成 ===")
    logger.info("耗时: %.1f 秒 (%.1f 分钟)", elapsed, elapsed / 60)
    logger.info("Collection 统计: %s", stats)
    logger.info("入库速度: %.1f 条/秒", total_inserted / elapsed if elapsed > 0 else 0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Chunk 向量化 + Milvus 入库")
    parser.add_argument("--chunks-dir", default=str(CHUNKS_DIR),
                        help="chunk JSON 文件目录 (默认: data/chunks)")
    parser.add_argument("--milvus-uri", default=DEFAULT_MILVUS_URI,
                        help=f"Milvus Lite db 文件或服务 URI (默认: {DEFAULT_MILVUS_URI})")
    parser.add_argument("--encode-batch-size", type=int, default=DEFAULT_ENCODE_BATCH,
                        help="text/table 每批编码的 chunk 数量 (默认: 128)")
    parser.add_argument("--image-batch-size", type=int, default=DEFAULT_IMAGE_ENCODE_BATCH,
                        help="image 每批编码的 chunk 数量 (默认: 1)")
    parser.add_argument("--insert-batch-size", type=int, default=DEFAULT_INSERT_BATCH,
                        help="每批插入 Milvus 的条数 (默认: 1000)")
    parser.add_argument("--no-build-index", action="store_true",
                        help="插入完成后跳过索引构建")
    parser.add_argument("--build-index-only", action="store_true",
                        help="仅构建索引（Collection 必须已存在并有数据）")
    parser.add_argument("--reindex", action="store_true",
                        help="清空现有 Collection 后重新入库（默认: 保留已有数据，upsert 去重）")
    parser.add_argument("--chunk-types", type=str, default=None,
                        help="仅处理指定类型的 chunk，逗号分隔，如 'image,table'（默认: 全部）")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if args.build_index_only:
        store = MilvusStore(uri=args.milvus_uri)
        store.build_index()
        return

    # 解析 chunk_types
    chunk_types = None
    if args.chunk_types:
        chunk_types = [t.strip() for t in args.chunk_types.split(",")]

    index_all(
        chunks_dir=Path(args.chunks_dir),
        milvus_uri=args.milvus_uri,
        encode_batch_size=args.encode_batch_size,
        image_encode_batch_size=args.image_batch_size,
        insert_batch_size=args.insert_batch_size,
        build_index_after=not args.no_build_index,
        reindex=args.reindex,
        chunk_types=chunk_types,
    )


if __name__ == "__main__":
    main()
