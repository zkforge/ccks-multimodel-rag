"""MinerU PDF 解析任务管理。

负责生成解析任务、构造 CLI 命令、校验输出文件，并记录失败文档以便重试。
"""

from __future__ import annotations

import subprocess
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ccks_rag.jsonl import append_jsonl, read_jsonl


VALID_MINERU_FILES = ("content_list.json", "middle.json", "markdown.md")


@dataclass(frozen=True)
class MinerUTask:
    split: str
    pdf_path: Path
    output_dir: Path

    @property
    def document(self) -> str:
        return self.pdf_path.name


def build_mineru_command(cli_command: str, pdf_path: str | Path, output_dir: str | Path, split: str) -> list[str]:
    # split 由调用方体现在 output_dir 路径中；MinerU CLI 本身没有 --source 参数。
    return [
        *shlex.split(cli_command),
        "-p",
        str(pdf_path),
        "-o",
        str(output_dir),
    ]


def is_valid_mineru_output(output_dir: str | Path) -> bool:
    directory = Path(output_dir)
    if not directory.exists():
        return False
    for path in _candidate_output_files(directory):
        if path.exists() and path.is_file():
            try:
                path.open("rb").close()
                return True
            except OSError:
                return False
    return False


def _candidate_output_files(directory: Path) -> list[Path]:
    direct = [directory / filename for filename in VALID_MINERU_FILES]
    nested = [
        *directory.rglob("*content_list.json"),
        *directory.rglob("*middle.json"),
        *directory.rglob("*.md"),
    ]
    return direct + nested


def build_tasks(config: dict[str, Any], split: str, limit_docs: int | None = None) -> list[MinerUTask]:
    documents_dir = Path(config["data"][f"{split}_documents_dir"])
    output_root = Path(config["mineru"]["output_root"]) / split
    tasks = [
        MinerUTask(split=split, pdf_path=pdf_path, output_dir=output_root / pdf_path.name)
        for pdf_path in sorted(documents_dir.glob("*.pdf"))
    ]
    return tasks[:limit_docs] if limit_docs else tasks


def load_failed_documents(error_log: str | Path) -> set[str]:
    path = Path(error_log)
    if not path.exists():
        return set()
    return {str(row.get("document")) for row in read_jsonl(path) if row.get("document")}


def select_retry_tasks(tasks: list[MinerUTask], failed_documents: set[str]) -> list[MinerUTask]:
    return [task for task in tasks if task.document in failed_documents]


def run_mineru_tasks(
    tasks: list[MinerUTask],
    cli_command: str,
    error_log: str | Path,
    force: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, Any]]:
    run = runner or subprocess.run
    failures: list[dict[str, Any]] = []
    for task in tasks:
        if not force and is_valid_mineru_output(task.output_dir):
            continue
        task.output_dir.mkdir(parents=True, exist_ok=True)
        command = build_mineru_command(cli_command, task.pdf_path, task.output_dir, task.split)
        try:
            result = run(command, text=True, capture_output=True)
        except OSError as exc:
            result = subprocess.CompletedProcess(command, returncode=127, stdout="", stderr=str(exc))
        if result.returncode != 0 or not is_valid_mineru_output(task.output_dir):
            failure = build_failure_record(task, result)
            failures.append(failure)
            append_jsonl(error_log, [failure])
    return failures


def build_failure_record(task: MinerUTask, result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    stderr = result.stderr
    if result.returncode == 0 and not stderr:
        stderr = "MinerU 命令返回成功，但输出目录缺少可读的 content_list.json、middle.json 或 markdown.md"
    return {
        "split": task.split,
        "document": task.document,
        "pdf_path": str(task.pdf_path),
        "output_dir": str(task.output_dir),
        "returncode": result.returncode,
        "stderr": stderr,
    }
