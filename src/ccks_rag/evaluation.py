"""预测结果评估指标实现。

负责按 gold/prediction/trace 计算 EM、ROUGE-1、BERTScore 与综合分，
并可按路由类型聚合分析不同问题路径的效果。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


BertScoreFn = Callable[[list[str], list[str]], list[float]]


def evaluate_predictions(
    gold_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]] | None = None,
    strict_ids: bool = False,
    bertscore_fn: BertScoreFn | None = None,
) -> dict[str, Any]:
    gold_by_id = {row["id"]: row for row in gold_rows}
    pred_by_id = _prediction_map(prediction_rows)
    extra_ids = set(pred_by_id) - set(gold_by_id)
    if extra_ids:
        raise ValueError(f"预测包含 gold 中不存在的 id: {sorted(extra_ids)}")
    missing_ids = set(gold_by_id) - set(pred_by_id)
    if strict_ids and missing_ids:
        raise ValueError(f"strict_ids 要求预测 id 与 gold 完全一致，缺少: {sorted(missing_ids)}")

    eval_ids = [row["id"] for row in gold_rows if row["id"] in pred_by_id]
    candidates = [str(pred_by_id[item_id].get("answer", "")) for item_id in eval_ids]
    references = [str(gold_by_id[item_id].get("answer", "")) for item_id in eval_ids]
    bert_scores = (bertscore_fn or compute_bertscore_f1)(candidates, references) if eval_ids else []
    per_item = []
    for item_id, candidate, reference, bert_f1 in zip(eval_ids, candidates, references, bert_scores):
        em = exact_match(candidate, reference)
        rouge = rouge1_f1(candidate, reference)
        final = final_score(float(bert_f1), rouge, em)
        per_item.append({"id": item_id, "em": em, "rouge1_f1": rouge, "bert_f1": float(bert_f1), "final_score": final})

    metrics = _aggregate(per_item)
    metrics.update(
        {
            "gold_count": len(gold_rows),
            "pred_count": len(prediction_rows),
            "missing_count": len(missing_ids),
            "evaluated_count": len(per_item),
            "by_route": _aggregate_by_route(per_item, trace_rows or []),
        }
    )
    return metrics


def exact_match(candidate: str, reference: str) -> float:
    return 1.0 if normalize_answer(candidate) == normalize_answer(reference) else 0.0


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    return re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\[\]【】<>《》]+", "", lowered)


def rouge1_f1(candidate: str, reference: str) -> float:
    candidate_tokens = _tokenize(candidate)
    reference_tokens = _tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return 0.0
    overlap = Counter(candidate_tokens) & Counter(reference_tokens)
    overlap_count = sum(overlap.values())
    if overlap_count == 0:
        return 0.0
    precision = overlap_count / len(candidate_tokens)
    recall = overlap_count / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def final_score(bert_f1: float, rouge_f1: float, em: float) -> float:
    return 0.5 * bert_f1 + 0.25 * rouge_f1 + 0.25 * em


def compute_bertscore_f1(candidates: list[str], references: list[str]) -> list[float]:
    try:
        from bert_score import score
    except ModuleNotFoundError as exc:
        raise RuntimeError("缺少 bert-score 依赖，无法计算正式 BERTScore") from exc
    _, _, f1 = score(candidates, references, model_type="bert-base-chinese", lang="zh", verbose=False)
    return [float(value) for value in f1]


def write_metrics(path: str | Path, metrics: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _prediction_map(prediction_rows: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    pred_by_id: dict[Any, dict[str, Any]] = {}
    for row in prediction_rows:
        item_id = row["id"]
        if item_id in pred_by_id:
            raise ValueError(f"预测 id 重复: {item_id}")
        pred_by_id[item_id] = row
    return pred_by_id


def _aggregate(items: list[dict[str, Any]]) -> dict[str, float]:
    if not items:
        return {"em": 0.0, "rouge1_f1": 0.0, "bert_f1": 0.0, "final_score": 0.0}
    return {
        key: sum(float(item[key]) for item in items) / len(items)
        for key in ("em", "rouge1_f1", "bert_f1", "final_score")
    }


def _aggregate_by_route(items: list[dict[str, Any]], trace_rows: list[dict[str, Any]]) -> dict[str, Any]:
    route_by_id = {row.get("id"): str(row.get("route", "unknown")) for row in trace_rows}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[route_by_id.get(item["id"], "unknown")].append(item)
    return {route: _aggregate(route_items) | {"count": len(route_items)} for route, route_items in sorted(grouped.items())}


def _tokenize(text: str) -> list[str]:
    try:
        import jieba

        return [token for token in jieba.cut(text) if token.strip()]
    except ModuleNotFoundError:
        compact = normalize_answer(text)
        return list(compact)
