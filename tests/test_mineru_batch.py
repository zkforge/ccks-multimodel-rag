"""验证 MinerU 批处理任务构造、失败记录和重试选择。"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ccks_rag.jsonl import read_jsonl
from ccks_rag.mineru import (
    MinerUTask,
    build_mineru_command,
    load_failed_documents,
    run_mineru_tasks,
    select_retry_tasks,
)


def test_build_mineru_command_contains_input_output_and_split(tmp_path: Path) -> None:
    pdf_path = tmp_path / "doc.pdf"
    output_dir = tmp_path / "mineru" / "doc.pdf"

    command = build_mineru_command("mineru", pdf_path, output_dir, "train")

    assert command[0] == "mineru"
    assert str(pdf_path) in command
    assert str(output_dir) in command
    assert "--source" not in command


def test_skip_existing_valid_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "mineru" / "doc.pdf"
    output_dir.mkdir(parents=True)
    (output_dir / "content_list.json").write_text("[]", encoding="utf-8")
    task = MinerUTask(split="train", pdf_path=tmp_path / "doc.pdf", output_dir=output_dir)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("有效 MinerU 输出存在时默认应跳过")

    failures = run_mineru_tasks([task], "mineru", tmp_path / "errors.jsonl", runner=fail_if_called)

    assert failures == []


def test_failed_parse_is_logged(tmp_path: Path) -> None:
    task = MinerUTask(
        split="train",
        pdf_path=tmp_path / "doc.pdf",
        output_dir=tmp_path / "mineru" / "doc.pdf",
    )
    error_log = tmp_path / "logs" / "mineru_parse_errors.jsonl"

    def failing_runner(*args, **kwargs):
        return subprocess.CompletedProcess(args=args[0], returncode=2, stdout="", stderr="boom")

    failures = run_mineru_tasks([task], "mineru", error_log, runner=failing_runner)

    assert len(failures) == 1
    rows = read_jsonl(error_log)
    assert rows[0]["document"] == "doc.pdf"
    assert rows[0]["returncode"] == 2
    assert rows[0]["stderr"] == "boom"


def test_missing_cli_is_logged(tmp_path: Path) -> None:
    task = MinerUTask(
        split="train",
        pdf_path=tmp_path / "doc.pdf",
        output_dir=tmp_path / "mineru" / "doc.pdf",
    )
    error_log = tmp_path / "logs" / "mineru_parse_errors.jsonl"

    def missing_runner(*args, **kwargs):
        raise FileNotFoundError("mineru not found")

    failures = run_mineru_tasks([task], "mineru", error_log, runner=missing_runner)

    assert len(failures) == 1
    rows = read_jsonl(error_log)
    assert rows[0]["document"] == "doc.pdf"
    assert rows[0]["returncode"] == 127
    assert "mineru not found" in rows[0]["stderr"]


def test_retry_failed_documents_only(tmp_path: Path) -> None:
    error_log = tmp_path / "logs" / "mineru_parse_errors.jsonl"
    failed_task = MinerUTask(
        split="train",
        pdf_path=tmp_path / "failed.pdf",
        output_dir=tmp_path / "mineru" / "failed.pdf",
    )
    healthy_task = MinerUTask(
        split="train",
        pdf_path=tmp_path / "healthy.pdf",
        output_dir=tmp_path / "mineru" / "healthy.pdf",
    )
    error_log.parent.mkdir(parents=True)
    error_log.write_text('{"document":"failed.pdf"}\n', encoding="utf-8")

    retry_tasks = select_retry_tasks([failed_task, healthy_task], load_failed_documents(error_log))

    assert retry_tasks == [failed_task]
