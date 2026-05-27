from __future__ import annotations

from pathlib import Path

import pytest

from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl, write_jsonl


def test_contract_runner_writes_predictions_traces_and_metrics(tmp_path: Path) -> None:
    from ccks_rag.pipeline import build_fake_runner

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

    runner = build_fake_runner(load_config("configs/default.yaml"))
    runner.run(input_path=input_path, split="train", output_dir=output_dir)

    assert (output_dir / "predictions.jsonl").exists()
    assert (output_dir / "traces.jsonl").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "config.yaml").exists()

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert predictions == [{"id": 1, "answer": "fake answer"}]
    assert isinstance(predictions[0]["id"], int)


def test_trace_contains_debug_contract(tmp_path: Path) -> None:
    from ccks_rag.pipeline import build_fake_runner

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

    runner = build_fake_runner(load_config("configs/default.yaml"))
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
    from ccks_rag.pipeline import build_fake_runner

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

    runner = build_fake_runner(load_config("configs/default.yaml"))
    runner.run(input_path=input_path, split="test", output_dir=output_dir)

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert predictions == [{"id": 3, "answer": "fake answer"}]


def test_vllm_runner_uses_configured_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    from ccks_rag import pipeline

    config = {
        "vllm": {"base_url": "http://127.0.0.1:8000/v1", "api_key": "EMPTY", "model": "model"},
        "reranker": {"model_name": "BAAI/bge-reranker-v2-m3"},
    }
    reranker = object()
    calls: dict[str, object] = {}

    def fake_build_reranker(received_config: dict[str, object], fake: bool = False) -> object:
        calls["config"] = received_config
        calls["fake"] = fake
        return reranker

    monkeypatch.setattr(pipeline, "build_index_retriever", lambda config, fake_embedding=False: pipeline.FakeRetriever())
    monkeypatch.setattr(pipeline, "build_reranker", fake_build_reranker)

    runner = pipeline.build_vllm_runner(config)

    assert runner.text_qa is not None
    assert runner.text_qa.reranker is reranker
    assert calls == {"config": config, "fake": False}
