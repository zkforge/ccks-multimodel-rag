#!/usr/bin/env python
"""批量调用 MinerU 解析 PDF 的命令行脚本。

按 split 构造 PDF 解析任务，支持强制重跑和只重试失败文档。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ccks_rag.config import load_config
from ccks_rag.mineru import build_tasks, load_failed_documents, run_mineru_tasks, select_retry_tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量调用 MinerU CLI 解析 PDF。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cli-command", help="覆盖配置中的 MinerU CLI 命令")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    mineru_config = config.get("mineru", {})
    cli_command = args.cli_command or str(mineru_config.get("cli_command", "mineru"))
    error_log = Path(mineru_config.get("error_log", "work/logs/mineru_parse_errors.jsonl"))

    tasks = build_tasks(config, split=args.split, limit_docs=args.limit_docs)
    if args.retry_failed:
        tasks = select_retry_tasks(tasks, load_failed_documents(error_log))

    failures = run_mineru_tasks(
        tasks=tasks,
        cli_command=cli_command,
        error_log=error_log,
        force=args.force,
    )
    print(f"tasks: {len(tasks)}")
    print(f"failures: {len(failures)}")
    print(f"error_log: {error_log}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
