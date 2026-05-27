#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config
from ccks_rag.pipeline import build_fake_runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 CCKS RAG 推理。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--doc-split", required=True, choices=["train", "test"])
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--backend", default="fake", choices=["fake"])
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.backend != "fake":
        raise ValueError("Issue 01 阶段只支持 fake backend")
    runner = build_fake_runner(config)
    outputs = runner.run(
        input_path=Path(args.input),
        split=args.doc_split,
        output_dir=Path(args.output_dir),
        limit_docs=args.limit_docs,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
