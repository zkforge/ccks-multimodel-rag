#!/usr/bin/env python
"""构建检索索引的命令行脚本。

读取 MinerU 输出生成 chunk，并写入本地 dense store；在 hybrid 模式下同时写入 BM25 索引。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.bm25_store import BM25Store
from ccks_rag.chunking import build_document_chunks, upsert_chunks
from ccks_rag.config import load_config
from ccks_rag.embeddings import build_embedding_model
from ccks_rag.milvus_store import DenseVectorStore
from ccks_rag.mineru import build_tasks
from ccks_rag.smoke import load_doc_list


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建 MinerU 文本 chunk 与 dense 检索索引。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--doc-list", help="只构建该文件列出的 document")
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--mode", default="dense", choices=["dense", "hybrid"])
    parser.add_argument("--fake-embedding", action="store_true", help="使用 deterministic fake embedding")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    embedding_model = build_embedding_model(config, fake=args.fake_embedding)
    chunk_path = Path(config["chunks"]["output_path"])
    vector_store = DenseVectorStore(config["retrieval"]["database_path"])
    sparse_store = BM25Store(config["retrieval"]["bm25_index_path"]) if args.mode == "hybrid" else None
    doc_filter = set(load_doc_list(args.doc_list)) if args.doc_list else None

    all_chunks = []
    for task in build_tasks(config, split=args.split, limit_docs=args.limit_docs):
        if doc_filter and task.document not in doc_filter:
            continue
        chunks = build_document_chunks(config, split=args.split, document=task.document)
        upsert_chunks(chunk_path, chunks)
        vector_store.upsert(chunks, embedding_model)
        if sparse_store:
            sparse_store.upsert(chunks)
        all_chunks.extend(chunks)

    print(f"split: {args.split}")
    print(f"documents: {len({chunk.document for chunk in all_chunks})}")
    print(f"chunks: {len(all_chunks)}")
    print(f"chunk_store: {chunk_path}")
    print(f"dense_store: {config['retrieval']['database_path']}")
    if sparse_store:
        print(f"bm25_store: {config['retrieval']['bm25_index_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
