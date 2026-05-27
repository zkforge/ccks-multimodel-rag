"""验证验证集运行的文档过滤、输出产物和配置覆盖。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from PIL import Image
import pytest

from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.pipeline import PipelineRunner
from ccks_rag.text_qa import TextQA
from ccks_rag.visual_qa import VisualPageQA


def test_val_run_uses_doc_list_only(tmp_path: Path) -> None:
    input_path = _write_questions(tmp_path)
    output_dir = tmp_path / "run"

    _build_runner(tmp_path).run(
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

    _build_runner(tmp_path).run(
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

    _build_runner(tmp_path).run(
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
    _build_runner(tmp_path).run(
        input_path=input_path,
        split="train",
        output_dir=tmp_path / "run",
        doc_filter={"doc-a.pdf"},
    )


def test_run_infer_can_override_retrieval_backend_to_hybrid(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("run_infer", Path("scripts/run_infer.py"))
    if spec is None or spec.loader is None:
        raise AssertionError("无法加载 scripts/run_infer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = module.load_runtime_config("configs/default.yaml", retrieval_mode="hybrid")

    assert config["retrieval"]["backend"] == "hybrid"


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


def _build_runner(tmp_path: Path) -> PipelineRunner:
    config = load_config("configs/default.yaml")
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(image_path, format="JPEG")
    client = _Client()
    return PipelineRunner(
        config=config,
        retriever=_Retriever(),
        evidence_builder=_EvidenceBuilder(image_path),  # type: ignore[arg-type]
        visual_qa=VisualPageQA(client=client, config=config),
        text_qa=TextQA(client=client, reranker=_Reranker(), config=config),
    )
