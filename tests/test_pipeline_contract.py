"""验证 PipelineRunner 输出产物、trace 合同和真实 runner 组装。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.pipeline import PipelineRunner
from ccks_rag.text_qa import TextQA
from ccks_rag.visual_qa import VisualPageQA


def test_contract_runner_writes_predictions_traces_and_metrics(tmp_path: Path) -> None:
    input_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "run"
    write_jsonl(
        input_path,
        [
            {
                "id": 1,
                "document": "doc.pdf",
                "question": "根据专利文本，该装置的主要功能是什么？",
            }
        ],
    )

    runner = _build_runner(tmp_path, answer="液压控制")
    runner.run(input_path=input_path, split="train", output_dir=output_dir)

    assert (output_dir / "predictions.jsonl").exists()
    assert (output_dir / "traces.jsonl").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "config.yaml").exists()

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert predictions == [{"id": 1, "answer": "液压控制"}]
    assert isinstance(predictions[0]["id"], int)


def test_trace_contains_debug_contract(tmp_path: Path) -> None:
    input_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "run"
    write_jsonl(
        input_path,
        [
            {
                "id": 2,
                "document": "doc.pdf",
                "question": "在文件中第7页的示意图中，编号为1的部件位于哪个部件上方？",
            }
        ],
    )

    runner = _build_runner(tmp_path, answer="部件A")
    runner.run(input_path=input_path, split="train", output_dir=output_dir)

    trace = read_jsonl(output_dir / "traces.jsonl")[0]
    required_keys = {
        "id",
        "split",
        "document",
        "question",
        "route",
        "raw_answer",
        "final_answer",
        "retry_count",
    }
    assert required_keys <= set(trace)


def test_contract_runner_does_not_read_test_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_path = tmp_path / "test.jsonl"
    output_dir = tmp_path / "run"
    write_jsonl(
        input_path,
        [
            {
                "id": 3,
                "document": "doc.pdf",
                "question": "根据专利文本，该装置包括什么？",
            }
        ],
    )

    original_open = Path.open

    def guarded_open(self: Path, *args, **kwargs):
        if self.as_posix().endswith("data/test/answers.jsonl"):
            raise AssertionError("contract runner 不允许读取 data/test/answers.jsonl")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)

    runner = _build_runner(tmp_path, answer="液压控制")
    runner.run(input_path=input_path, split="test", output_dir=output_dir)

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert predictions == [{"id": 3, "answer": "液压控制"}]


def test_runner_resumes_and_reports_incremental_progress(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "run"
    write_jsonl(
        input_path,
        [
            {
                "id": 1,
                "document": "doc.pdf",
                "question": "根据专利文本，该装置的主要功能是什么？",
            },
            {
                "id": 2,
                "document": "doc.pdf",
                "question": "根据专利文本，该装置包括什么？",
            },
        ],
    )
    write_jsonl(output_dir / "predictions.jsonl", [{"id": 1, "answer": "已完成"}])
    write_jsonl(output_dir / "traces.jsonl", [{"id": 1, "route": "text_qa"}])

    runner = _build_runner(tmp_path, answer="液压控制")
    runner.run(input_path=input_path, split="train", output_dir=output_dir, resume=True, progress_every=1)

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    traces = read_jsonl(output_dir / "traces.jsonl")
    captured = capsys.readouterr().out

    assert predictions == [{"id": 1, "answer": "已完成"}, {"id": 2, "answer": "液压控制"}]
    assert [trace["id"] for trace in traces] == [1, 2]
    assert "progress: start total=2 pending=1 skipped=1" in captured
    assert "progress: done=2/2 current_id=2 new=1/1" in captured


def test_runner_can_continue_after_single_row_error(tmp_path: Path) -> None:
    input_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "run"
    write_jsonl(
        input_path,
        [
            {"id": 1, "document": "doc.pdf", "question": "根据专利文本，该装置的主要功能是什么？"},
            {"id": 2, "document": "doc.pdf", "question": "根据专利文本，该装置包括什么？"},
        ],
    )
    runner = _build_runner(tmp_path, answer="液压控制")
    original_run_one = runner.run_one

    def fail_first(row: dict[str, Any], split: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if row["id"] == 1:
            raise RuntimeError("模拟单条失败")
        return original_run_one(row, split)

    runner.run_one = fail_first  # type: ignore[method-assign]
    runner.run(input_path=input_path, split="train", output_dir=output_dir, continue_on_error=True)

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    traces = read_jsonl(output_dir / "traces.jsonl")

    assert predictions == [{"id": 1, "answer": ""}, {"id": 2, "answer": "液压控制"}]
    assert traces[0]["status"] == "failed"
    assert traces[0]["error_message"] == "模拟单条失败"
    assert traces[1]["id"] == 2


def test_vllm_runner_uses_configured_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    from ccks_rag import pipeline

    config = {
        "vllm": {"base_url": "http://127.0.0.1:8000/v1", "api_key": "EMPTY", "model": "model"},
        "reranker": {"model_name": "BAAI/bge-reranker-v2-m3"},
    }
    reranker = object()
    calls: dict[str, object] = {}

    def record_build_reranker(received_config: dict[str, object]) -> object:
        calls["config"] = received_config
        return reranker

    monkeypatch.setattr(pipeline, "build_index_retriever", lambda config: _Retriever())
    monkeypatch.setattr(pipeline, "build_reranker", record_build_reranker)

    runner = pipeline.build_vllm_runner(config)

    assert runner.text_qa is not None
    assert runner.text_qa.reranker is reranker
    assert calls == {"config": config}


class _Client:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def chat(self, prompt: str, image_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        return {"content": f"答案：{self.answer}", "raw": {"model": "local-test"}}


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


class _EvidenceBuilder:
    def __init__(self, image_path: Path) -> None:
        self.image_path = image_path

    def build_for_page(self, item: dict[str, Any], split: str, page: int) -> dict[str, Any]:
        return {
            "id": item["id"],
            "split": split,
            "document": item["document"],
            "question": item["question"],
            "page": page,
            "image_path": str(self.image_path),
            "page_text": "目标页文本",
        }


def _build_runner(tmp_path: Path, answer: str) -> PipelineRunner:
    config = load_config("configs/default.yaml")
    client = _Client(answer)
    image_path = tmp_path / "page.jpg"
    image_path.write_bytes(b"jpeg")
    return PipelineRunner(
        config=config,
        retriever=_Retriever(),
        evidence_builder=_EvidenceBuilder(image_path),  # type: ignore[arg-type]
        visual_qa=VisualPageQA(client=client, config=config),
        text_qa=TextQA(client=client, reranker=_Reranker(), config=config),
    )
