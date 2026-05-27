#!/usr/bin/env python
"""评估预测文件的命令行脚本。

读取 gold、predictions 和可选 trace，计算综合指标并写出 metrics.json。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config
from ccks_rag.documents import load_doc_list
from ccks_rag.evaluation import evaluate_predictions, write_metrics
from ccks_rag.jsonl import read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评估 predictions.jsonl。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--trace")
    parser.add_argument("--doc-list", help="只评估该文件列出的 document")
    parser.add_argument("--output")
    parser.add_argument("--strict-ids", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    trace_rows = read_jsonl(args.trace) if args.trace else None
    gold_rows = read_jsonl(args.gold)
    if args.doc_list:
        doc_filter = set(load_doc_list(args.doc_list))
        gold_rows = [row for row in gold_rows if str(row.get("document", "")) in doc_filter]
    metrics = evaluate_predictions(
        gold_rows=gold_rows,
        prediction_rows=read_jsonl(args.pred),
        trace_rows=trace_rows,
        strict_ids=args.strict_ids,
    )
    output = Path(args.output or Path(args.pred).with_name("metrics.json"))
    write_metrics(output, metrics)
    print(f"metrics: {output}")
    print(f"final_score: {metrics['final_score']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
