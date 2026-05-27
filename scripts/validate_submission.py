#!/usr/bin/env python
"""校验提交文件的命令行脚本。

检查 submission.jsonl 的字段、id 类型、顺序以及可选 trace 覆盖关系。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.jsonl import read_jsonl
from ccks_rag.submission import validate_submission_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="校验 submission.jsonl 格式、顺序和 trace 覆盖。")
    parser.add_argument("--input", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--trace")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    validate_submission_rows(
        input_rows=read_jsonl(args.input),
        submission_rows=read_jsonl(args.submission),
        trace_rows=read_jsonl(args.trace) if args.trace else None,
    )
    print("submission valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
