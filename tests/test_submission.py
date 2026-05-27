"""验证提交文件导出、格式约束和断点续跑输出。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.pipeline import PipelineRunner
from ccks_rag.submission import export_submission, validate_submission_rows
from ccks_rag.text_qa import TextQA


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
    _build_runner().run(input_path, split="test", output_dir=tmp_path / "run")


def test_resume_skips_completed_ids(tmp_path: Path) -> None:
    input_path = _write_test_questions(tmp_path)
    output_dir = tmp_path / "run"
    write_jsonl(output_dir / "predictions.jsonl", [{"id": 1, "answer": "done"}])
    write_jsonl(output_dir / "traces.jsonl", [{"id": 1, "route": "text_qa"}])

    _build_runner().run(input_path, split="test", output_dir=output_dir, resume=True)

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


class _Client:
    def chat(self, prompt: str, image_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        return {"content": "答案：液压控制", "raw": {"model": "local-test"}}


class _Retriever:
    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": f"{split}:{document}:p0001:block_text:0000",
                "split": split,
                "document": document,
                "text": "该装置的主要功能是液压控制。",
                "score": 1.0,
            }
        ][:top_k]


class _Reranker:
    def rerank(self, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        return candidates[:top_k]


def _build_runner() -> PipelineRunner:
    config = {"retrieval": {"rerank_top_k": 2}, "vllm": {"max_retries": 0}, "generation": {"retry_on_too_long_chars": 80}}
    return PipelineRunner(
        config=config,
        retriever=_Retriever(),
        text_qa=TextQA(client=_Client(), reranker=_Reranker(), config=config),
    )
