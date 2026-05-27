#!/usr/bin/env python
"""运行真实端到端 smoke 的命令行脚本。

在固定文档列表上校验解析产物、索引和 vLLM 配置，然后执行小规模真实推理与评估。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config, merge_overrides
from ccks_rag.jsonl import read_jsonl
from ccks_rag.pipeline import build_vllm_runner
from ccks_rag.smoke import load_doc_list, run_real_smoke, validate_real_smoke_inputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行固定文档列表的真实 smoke。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--doc-list", default="configs/smoke_docs.txt")
    parser.add_argument("--output-dir", default="work/runs/real_smoke")
    parser.add_argument("--fake-embedding", action="store_true", help="仅用于本地合同调试；真实 smoke 不应使用")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = merge_overrides(load_config(args.config), {"retrieval": {"backend": "hybrid"}})
    rows = read_jsonl(config["data"]["train_questions"])
    doc_list = load_doc_list(args.doc_list)
    validate_real_smoke_inputs(config, rows, doc_list, split="train")
    outputs = run_real_smoke(
        config=config,
        rows=rows,
        doc_list=doc_list,
        output_dir=args.output_dir,
        runner=build_vllm_runner(config, fake_embedding=args.fake_embedding),
        split="train",
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
