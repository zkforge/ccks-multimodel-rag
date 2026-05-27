from __future__ import annotations

from pathlib import Path

import pytest

from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.pipeline import build_fake_runner


def test_val_run_uses_doc_list_only(tmp_path: Path) -> None:
    input_path = _write_questions(tmp_path)
    output_dir = tmp_path / "run"

    build_fake_runner(load_config("configs/default.yaml")).run(
        input_path=input_path,
        split="train",
        output_dir=output_dir,
        doc_filter={"doc-b.pdf"},
    )

    traces = read_jsonl(output_dir / "traces.jsonl")
    assert {trace["document"] for trace in traces} == {"doc-b.pdf"}


def test_val_run_outputs_predictions_traces_and_metrics(tmp_path: Path) -> None:
    input_path = _write_questions(tmp_path)
    output_dir = tmp_path / "run"

    build_fake_runner(load_config("configs/default.yaml")).run(
        input_path=input_path,
        split="train",
        output_dir=output_dir,
        doc_filter={"doc-a.pdf"},
    )

    assert (output_dir / "predictions.jsonl").exists()
    assert (output_dir / "traces.jsonl").exists()
    assert (output_dir / "metrics.json").exists()


def test_val_run_metrics_include_route_breakdown(tmp_path: Path) -> None:
    input_path = _write_questions(tmp_path)
    output_dir = tmp_path / "run"

    build_fake_runner(load_config("configs/default.yaml")).run(
        input_path=input_path,
        split="train",
        output_dir=output_dir,
        doc_filter={"doc-a.pdf", "doc-b.pdf"},
    )

    metrics = read_jsonl(output_dir / "metrics.json")[0]
    assert "by_route" in metrics
    assert metrics["by_route"]["text_qa"] >= 1


def test_val_run_never_reads_test_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_path = _write_questions(tmp_path)
    original_open = Path.open

    def guarded_open(self: Path, *args, **kwargs):
        if self.as_posix().endswith("data/test/answers.jsonl"):
            raise AssertionError("validation run 不允许读取 data/test/answers.jsonl")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    build_fake_runner(load_config("configs/default.yaml")).run(
        input_path=input_path,
        split="train",
        output_dir=tmp_path / "run",
        doc_filter={"doc-a.pdf"},
    )


def _write_questions(tmp_path: Path) -> Path:
    path = tmp_path / "train.jsonl"
    write_jsonl(
        path,
        [
            {"id": 1, "document": "doc-a.pdf", "question": "第7页中编号1影响哪个部件？", "answer": "部件A"},
            {"id": 2, "document": "doc-b.pdf", "question": "根据专利文本，该装置的主要功能是什么？", "answer": "液压控制"},
        ],
    )
    return path
