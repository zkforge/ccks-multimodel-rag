#!/usr/bin/env python
"""创建文档级训练/验证划分的命令行脚本。

读取训练问题 JSONL，按 document 去重后划分并输出 train_docs.txt 与 val_docs.txt。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl
from ccks_rag.splitting import create_document_split, write_document_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="创建 document-level train/val split。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", help="覆盖配置中的 train questions")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    split_config = config.get("splits", {})
    rows = read_jsonl(args.input or config["data"]["train_questions"])
    train_docs, val_docs = create_document_split(
        rows,
        train_ratio=float(split_config.get("train_ratio", 0.8)),
        seed=int(config.get("project", {}).get("seed", 20260527)),
    )
    outputs = write_document_split(split_config.get("output_dir", "work/splits"), train_docs, val_docs)
    print(f"train_docs: {len(train_docs)} -> {outputs['train_docs']}")
    print(f"val_docs: {len(val_docs)} -> {outputs['val_docs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
