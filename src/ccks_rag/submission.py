"""提交文件导出与格式校验。

负责按输入问题顺序合并预测答案，生成仅包含 id 和 answer 的 submission JSONL，
并校验 id 类型、顺序和 trace 覆盖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ccks_rag.jsonl import read_jsonl, write_jsonl


def export_submission(input_rows: list[dict[str, Any]], prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pred_by_id = _unique_by_id(prediction_rows, "prediction")
    submission = []
    for row in input_rows:
        item_id = row["id"]
        if item_id not in pred_by_id:
            raise ValueError(f"缺少预测 id: {item_id}")
        answer = str(pred_by_id[item_id].get("answer", ""))
        submission.append({"id": _numeric_id(item_id), "answer": answer})
    return submission


def validate_submission_rows(
    input_rows: list[dict[str, Any]],
    submission_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]] | None = None,
) -> None:
    expected_ids = [_numeric_id(row["id"]) for row in input_rows]
    actual_ids = []
    for row in submission_rows:
        if set(row) != {"id", "answer"}:
            raise ValueError("submission 每行只能包含 id 和 answer")
        actual_ids.append(_numeric_id(row["id"]))
        if not isinstance(row["answer"], str):
            raise ValueError("submission answer 必须是字符串")
    if actual_ids != expected_ids:
        raise ValueError("submission id 顺序必须与 input 完全一致")
    if trace_rows is not None:
        trace_ids = {_numeric_id(row["id"]) for row in trace_rows}
        missing = set(expected_ids) - trace_ids
        if missing:
            raise ValueError(f"trace 缺少 submission id: {sorted(missing)}")


def export_submission_file(input_path: str | Path, pred_path: str | Path, output_path: str | Path) -> None:
    rows = export_submission(read_jsonl(input_path), read_jsonl(pred_path))
    write_jsonl(output_path, rows)


def _unique_by_id(rows: list[dict[str, Any]], name: str) -> dict[int, dict[str, Any]]:
    mapped: dict[int, dict[str, Any]] = {}
    for row in rows:
        item_id = _numeric_id(row["id"])
        if item_id in mapped:
            raise ValueError(f"{name} id 重复: {item_id}")
        mapped[item_id] = row
    return mapped


def _numeric_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"id 必须是数字 int: {value!r}")
    return value
