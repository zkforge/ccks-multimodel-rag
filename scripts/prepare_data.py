#!/usr/bin/env python
"""准备页面级证据的命令行脚本。

根据问题中的显式页码读取 MinerU 文本并渲染页面图，输出视觉问答所需 evidence JSONL。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config
from ccks_rag.documents import load_doc_list
from ccks_rag.evidence import EvidenceBuilder
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.pipeline import select_rows
from ccks_rag.router import extract_page_number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="根据问题中的显式页码准备页面证据和整页图缓存。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--input", help="覆盖配置中的问题 JSONL 路径")
    parser.add_argument("--output", help="页面证据 JSONL 输出路径")
    parser.add_argument("--doc-list", help="只处理该文件列出的 document")
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--skip-missing-page", action="store_true", help="跳过没有显式页码的问题")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    input_path = Path(args.input or config["data"][f"{args.split}_questions"])
    output_path = Path(
        args.output
        or Path(config.get("project", {}).get("work_dir", "work")) / "evidence" / args.split / "page_evidence.jsonl"
    )

    builder = EvidenceBuilder(config)
    evidence_rows = []
    skipped = 0
    doc_filter = set(load_doc_list(args.doc_list)) if args.doc_list else None
    for row in select_rows(read_jsonl(input_path), limit_docs=args.limit_docs, doc_filter=doc_filter):
        if extract_page_number(str(row.get("question", ""))) is None:
            if args.skip_missing_page:
                skipped += 1
                continue
            raise ValueError(f"问题缺少显式页码，无法准备页面证据: id={row.get('id')}")
        evidence_rows.append(builder.build(row, split=args.split))

    write_jsonl(output_path, evidence_rows)
    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"evidence: {len(evidence_rows)}")
    print(f"skipped: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
