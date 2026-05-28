#!/usr/bin/env python
"""运行 RAG 推理的命令行脚本。

使用 vLLM runner，支持文档过滤、路由过滤、断点续跑和结果落盘。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config, merge_overrides
from ccks_rag.documents import load_doc_list
from ccks_rag.pipeline import build_vllm_runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 CCKS RAG 推理。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--doc-split", required=True, choices=["train", "test"])
    parser.add_argument("--doc-list", help="只运行该文件列出的 document")
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--retrieval-mode", choices=["dense", "hybrid"], help="覆盖配置中的 retrieval.backend")
    parser.add_argument("--route-filter", help="逗号分隔的 route 类型列表，例如 page_spatial,page_component")
    parser.add_argument("--resume", action="store_true", help="跳过 output-dir 中 predictions.jsonl 已完成的 id")
    parser.add_argument("--progress-every", type=int, default=10, help="每处理 N 条打印一次进度；设为 0 可关闭")
    parser.add_argument(
        "--no-incremental-write",
        action="store_true",
        help="关闭逐条追加写 predictions.jsonl 和 traces.jsonl，恢复为结束后统一落盘",
    )
    parser.add_argument("--continue-on-error", action="store_true", help="单条推理失败时写入失败 trace 并继续后续问题")
    parser.add_argument("--output-dir", required=True)
    return parser


def load_runtime_config(config_path: str, retrieval_mode: str | None = None) -> dict:
    config = load_config(config_path)
    if retrieval_mode:
        return merge_overrides(config, {"retrieval": {"backend": retrieval_mode}})
    return config


def main() -> int:
    args = build_parser().parse_args()
    config = load_runtime_config(args.config, args.retrieval_mode)
    runner = build_vllm_runner(config)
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
        progress_every=args.progress_every,
        incremental_write=not args.no_incremental_write,
        continue_on_error=args.continue_on_error,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
