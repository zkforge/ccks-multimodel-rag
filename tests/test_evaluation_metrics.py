"""验证文档级划分、评估指标计算和评估脚本行为。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ccks_rag.evaluation import evaluate_predictions
from ccks_rag.splitting import create_document_split


def test_document_split_has_no_overlap() -> None:
    train_docs, val_docs = create_document_split(_gold_rows(), train_ratio=0.5, seed=1)

    assert set(train_docs).isdisjoint(val_docs)


def test_same_document_questions_stay_in_same_split() -> None:
    train_docs, val_docs = create_document_split(_gold_rows(), train_ratio=0.5, seed=1)
    assignment = {document: "train" for document in train_docs} | {document: "val" for document in val_docs}

    assert assignment["doc-a.pdf"] in {"train", "val"}
    assert len({assignment[row["document"]] for row in _gold_rows() if row["document"] == "doc-a.pdf"}) == 1


def test_metrics_include_em_rouge_bertscore_and_final_score() -> None:
    metrics = evaluate_predictions(
        _gold_rows()[:1],
        [{"id": 1, "answer": "液压控制"}],
        bertscore_fn=lambda candidates, references: [0.8],
    )

    assert {"em", "rouge1_f1", "bert_f1", "final_score"} <= set(metrics)
    assert metrics["em"] == 1.0
    assert metrics["bert_f1"] == 0.8
    assert metrics["final_score"] == pytest.approx(0.9)


def test_metrics_grouped_by_route() -> None:
    metrics = evaluate_predictions(
        _gold_rows()[:2],
        [{"id": 1, "answer": "液压控制"}, {"id": 2, "answer": "部件A"}],
        trace_rows=[{"id": 1, "route": "text_qa"}, {"id": 2, "route": "page_component"}],
        bertscore_fn=lambda candidates, references: [1.0, 1.0],
    )

    assert metrics["by_route"]["text_qa"]["count"] == 1
    assert metrics["by_route"]["page_component"]["count"] == 1


def test_subset_predictions_evaluate_only_predicted_ids() -> None:
    metrics = evaluate_predictions(
        _gold_rows(),
        [{"id": 1, "answer": "液压控制"}],
        bertscore_fn=lambda candidates, references: [1.0],
    )

    assert metrics["gold_count"] == 3
    assert metrics["pred_count"] == 1
    assert metrics["missing_count"] == 2
    assert metrics["evaluated_count"] == 1


def test_strict_mode_requires_exact_id_match() -> None:
    with pytest.raises(ValueError, match="strict_ids"):
        evaluate_predictions(
            _gold_rows(),
            [{"id": 1, "answer": "液压控制"}],
            strict_ids=True,
            bertscore_fn=lambda candidates, references: [1.0],
        )


def test_extra_prediction_ids_fail() -> None:
    with pytest.raises(ValueError, match="不存在"):
        evaluate_predictions(
            _gold_rows(),
            [{"id": 99, "answer": "额外"}],
            bertscore_fn=lambda candidates, references: [],
        )


def test_duplicate_prediction_ids_fail() -> None:
    with pytest.raises(ValueError, match="重复"):
        evaluate_predictions(
            _gold_rows(),
            [{"id": 1, "answer": "a"}, {"id": 1, "answer": "b"}],
            bertscore_fn=lambda candidates, references: [1.0],
        )


def test_eval_predictions_cli_filters_gold_by_doc_list(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "predictions.jsonl"
    doc_list_path = tmp_path / "val_docs.txt"
    output_path = tmp_path / "metrics.json"
    gold_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in _gold_rows()) + "\n",
        encoding="utf-8",
    )
    pred_path.write_text("", encoding="utf-8")
    doc_list_path.write_text("doc-b.pdf\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            "scripts/eval_predictions.py",
            "--config",
            "configs/default.yaml",
            "--gold",
            str(gold_path),
            "--pred",
            str(pred_path),
            "--doc-list",
            str(doc_list_path),
            "--output",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    metrics = json.loads(output_path.read_text(encoding="utf-8"))
    assert metrics["gold_count"] == 1
    assert metrics["missing_count"] == 1


def _gold_rows() -> list[dict[str, object]]:
    return [
        {"id": 1, "document": "doc-a.pdf", "question": "q1", "answer": "液压控制"},
        {"id": 2, "document": "doc-a.pdf", "question": "q2", "answer": "部件A"},
        {"id": 3, "document": "doc-b.pdf", "question": "q3", "answer": "阀门"},
    ]
