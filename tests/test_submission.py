from __future__ import annotations

from pathlib import Path

import pytest

from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.pipeline import build_fake_runner
from ccks_rag.submission import export_submission, validate_submission_rows


def test_submission_contains_only_numeric_id_and_answer() -> None:
    submission = export_submission(
        [{"id": 1, "document": "doc.pdf", "question": "q"}],
        [{"id": 1, "answer": "答案", "extra": "允许 prediction 有 trace 外字段"}],
    )

    assert submission == [{"id": 1, "answer": "答案"}]
    assert set(submission[0]) == {"id", "answer"}
    assert isinstance(submission[0]["id"], int)


def test_test_inference_refuses_to_read_answers_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_path = _write_test_questions(tmp_path)
    original_open = Path.open

    def guarded_open(self: Path, *args, **kwargs):
        if self.as_posix().endswith("data/test/answers.jsonl"):
            raise AssertionError("test inference 不允许读取 data/test/answers.jsonl")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    build_fake_runner(load_config("configs/default.yaml")).run(input_path, split="test", output_dir=tmp_path / "run")


def test_resume_skips_completed_ids(tmp_path: Path) -> None:
    input_path = _write_test_questions(tmp_path)
    output_dir = tmp_path / "run"
    write_jsonl(output_dir / "predictions.jsonl", [{"id": 1, "answer": "done"}])
    write_jsonl(output_dir / "traces.jsonl", [{"id": 1, "route": "text_qa"}])

    build_fake_runner(load_config("configs/default.yaml")).run(input_path, split="test", output_dir=output_dir, resume=True)

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert [row["id"] for row in predictions] == [1, 2]
    assert predictions[0]["answer"] == "done"


def test_submission_order_matches_input_order() -> None:
    submission = export_submission(
        [{"id": 2, "document": "b.pdf", "question": "q2"}, {"id": 1, "document": "a.pdf", "question": "q1"}],
        [{"id": 1, "answer": "a"}, {"id": 2, "answer": "b"}],
    )

    assert [row["id"] for row in submission] == [2, 1]


def test_trace_saved_for_each_submission_row() -> None:
    input_rows = [{"id": 1, "document": "a.pdf", "question": "q1"}, {"id": 2, "document": "b.pdf", "question": "q2"}]
    submission_rows = [{"id": 1, "answer": "a"}, {"id": 2, "answer": "b"}]

    validate_submission_rows(input_rows, submission_rows, trace_rows=[{"id": 1}, {"id": 2}])


def _write_test_questions(tmp_path: Path) -> Path:
    path = tmp_path / "test.jsonl"
    write_jsonl(
        path,
        [
            {"id": 1, "document": "doc-a.pdf", "question": "根据专利文本，该装置的主要功能是什么？"},
            {"id": 2, "document": "doc-b.pdf", "question": "根据专利文本，该装置包括什么？"},
        ],
    )
    return path
