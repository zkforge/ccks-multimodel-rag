#!/usr/bin/env python
"""导出比赛提交文件的命令行脚本。

按输入问题顺序从 predictions.jsonl 提取答案，生成 submission.jsonl。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.submission import export_submission_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按输入顺序从 predictions.jsonl 导出 submission.jsonl。")
    parser.add_argument("--input", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    export_submission_file(args.input, args.pred, args.output)
    print(f"submission: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
