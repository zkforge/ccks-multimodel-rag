from __future__ import annotations

from pathlib import Path

import pytest

from ccks_rag.pipeline import build_fake_runner
from ccks_rag.smoke import run_real_smoke, validate_real_smoke_inputs, validate_smoke_route_coverage


def test_real_smoke_requires_real_artifacts(tmp_path: Path) -> None:
    config = _config(tmp_path)

    with pytest.raises(FileNotFoundError, match="MinerU|dense"):
        validate_real_smoke_inputs(config, _rows(), ["doc-a.pdf", "doc-b.pdf"])


def test_real_smoke_outputs_all_required_files(tmp_path: Path) -> None:
    config = _config(tmp_path)
    outputs = run_real_smoke(
        config,
        rows=_rows(),
        doc_list=["doc-a.pdf", "doc-b.pdf"],
        output_dir=tmp_path / "real_smoke",
        runner=build_fake_runner(config),
        bertscore_fn=lambda candidates, references: [0.0 for _ in candidates],
    )

    assert outputs["predictions"].exists()
    assert outputs["traces"].exists()
    assert outputs["metrics"].exists()
    assert outputs["config"].exists()


def test_real_smoke_metrics_are_complete(tmp_path: Path) -> None:
    config = _config(tmp_path)
    outputs = run_real_smoke(
        config,
        rows=_rows(),
        doc_list=["doc-a.pdf", "doc-b.pdf"],
        output_dir=tmp_path / "real_smoke",
        runner=build_fake_runner(config),
        bertscore_fn=lambda candidates, references: [0.5 for _ in candidates],
    )

    metrics_text = outputs["metrics"].read_text(encoding="utf-8")
    for key in ("em", "rouge1_f1", "bert_f1", "final_score"):
        assert f'"{key}"' in metrics_text


def test_real_smoke_doc_list_covers_required_routes() -> None:
    validate_smoke_route_coverage(_rows())


def test_real_smoke_trace_contains_required_routes(tmp_path: Path) -> None:
    config = _config(tmp_path)
    outputs = run_real_smoke(
        config,
        rows=_rows(),
        doc_list=["doc-a.pdf", "doc-b.pdf"],
        output_dir=tmp_path / "real_smoke",
        runner=build_fake_runner(config),
        bertscore_fn=lambda candidates, references: [0.0 for _ in candidates],
    )

    trace_text = outputs["traces"].read_text(encoding="utf-8")
    assert "page_component" in trace_text
    assert "text_qa" in trace_text


def _config(tmp_path: Path) -> dict[str, object]:
    return {
        "project": {"work_dir": str(tmp_path / "work")},
        "mineru": {"output_root": str(tmp_path / "mineru")},
        "render": {"output_root": str(tmp_path / "pages"), "image_format": "jpeg"},
        "retrieval": {
            "backend": "hybrid",
            "database_path": str(tmp_path / "milvus.jsonl"),
            "bm25_index_path": str(tmp_path / "bm25.pkl"),
        },
        "vllm": {"base_url": "http://127.0.0.1:8000/v1"},
    }


def _rows() -> list[dict[str, object]]:
    return [
        {
            "id": 1,
            "document": "doc-a.pdf",
            "question": "在文件中第7页的示意图中，编号为1的部件位于哪个部件上方？",
            "answer": "部件A",
        },
        {
            "id": 2,
            "document": "doc-a.pdf",
            "question": "第7页中编号1影响哪个部件？",
            "answer": "部件B",
        },
        {"id": 3, "document": "doc-b.pdf", "question": "根据专利文本，该装置的主要功能是什么？", "answer": "液压控制"},
    ]
