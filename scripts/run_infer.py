#!/usr/bin/env python
"""运行 RAG 推理的命令行脚本。

根据 backend 选择 fake 或 vLLM runner，支持文档过滤、路由过滤、断点续跑和结果落盘。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config
from ccks_rag.pipeline import build_fake_runner, build_vllm_runner
from ccks_rag.smoke import load_doc_list


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 CCKS RAG 推理。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--doc-split", required=True, choices=["train", "test"])
    parser.add_argument("--doc-list", help="只运行该文件列出的 document")
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--backend", default="fake", choices=["fake", "vllm"])
    parser.add_argument("--route-filter", help="逗号分隔的 route 类型列表，例如 page_spatial,page_component")
    parser.add_argument("--fake-embedding", action="store_true", help="vllm backend 下使用 fake embedding 读取本地索引")
    parser.add_argument("--resume", action="store_true", help="跳过 output-dir 中 predictions.jsonl 已完成的 id")
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    runner = build_fake_runner(config) if args.backend == "fake" else build_vllm_runner(config, fake_embedding=args.fake_embedding)
    route_filter = {item.strip() for item in args.route_filter.split(",") if item.strip()} if args.route_filter else None
    doc_filter = set(load_doc_list(args.doc_list)) if args.doc_list else None
    outputs = runner.run(
        input_path=Path(args.input),
        split=args.doc_split,
        output_dir=Path(args.output_dir),
        limit_docs=args.limit_docs,
        route_filter=route_filter,
        doc_filter=doc_filter,
        resume=args.resume,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
