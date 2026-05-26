"""
答案评估脚本。

按题目 ID 对齐标准答案和预测答案，计算 README 中定义的三项指标：

    final_score = 0.5 * bert_f1 + 0.25 * rouge1_f1 + 0.25 * em

用法::

    uv run python src/evaluation/evaluate_answers.py \
        --gold data/test/answers.jsonl \
        --pred data/test/answers_qwen_vl.jsonl \
        --output data/test/eval_qwen_vl.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"jieba(\..*)?")
warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated.*")

import jieba
import torch
from bert_score import score as bert_score

# 支持直接 python src/evaluation/evaluate_answers.py 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logger = logging.getLogger(__name__)

DEFAULT_BERT_MODEL = "bert-base-chinese"
ANSWER_PREFIX_PATTERN = re.compile(r"^(答案是|答案为|答案|答复|回答|答)[:：,，\s]*")


@dataclass(frozen=True)
class AnswerRecord:
    """单条答案记录。"""

    id: Any
    answer: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class EvalItem:
    """单题评估结果。"""

    id: Any
    gold: str
    pred: str
    bert_f1: float
    rouge1_f1: float
    em: float
    final_score: float


def normalize_answer(text: Any, strip_prefix: bool = True) -> str:
    """保守归一化答案文本，用于 EM、ROUGE 和 BERTScore 输入。

    Args:
        text: 原始答案字段。
        strip_prefix: 是否去掉“答案是：”“答：”等常见生成前缀。

    Returns:
        归一化后的字符串。
    """
    if text is None:
        return ""

    normalized = str(text).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    if strip_prefix:
        normalized = ANSWER_PREFIX_PATTERN.sub("", normalized).strip()
    return normalized


def rouge1_f1(prediction: str, reference: str) -> float:
    """使用 jieba 分词计算中文 ROUGE-1 F1。"""
    pred_tokens = _jieba_tokens(prediction)
    ref_tokens = _jieba_tokens(reference)

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)
    overlap = sum((pred_counter & ref_counter).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    """归一化后完全一致记 1，否则记 0。"""
    return 1.0 if prediction == reference else 0.0


def load_answers(
    path: Path,
    id_field: str,
    answer_field: str,
) -> tuple[dict[str, AnswerRecord], list[Any]]:
    """读取 JSONL 答案文件。

    Args:
        path: JSONL 文件路径。
        id_field: ID 字段名。
        answer_field: 答案字段名。

    Returns:
        ``(id -> AnswerRecord, duplicate_ids)``。重复 ID 保留首次出现的记录。
    """
    records: dict[str, AnswerRecord] = {}
    duplicate_ids: list[Any] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            if id_field not in row:
                raise ValueError(f"{path}:{line_no} 缺少字段 {id_field!r}")
            if answer_field not in row:
                raise ValueError(f"{path}:{line_no} 缺少字段 {answer_field!r}")

            record_id = row[id_field]
            key = str(record_id)
            if key in records:
                duplicate_ids.append(record_id)
                continue

            records[key] = AnswerRecord(
                id=record_id,
                answer=normalize_answer(row[answer_field]),
                raw=row,
            )

    return records, duplicate_ids


def evaluate(
    gold_path: Path,
    pred_path: Path,
    output_path: Path | None,
    id_field: str,
    answer_field: str,
    bert_model: str,
    device: str,
    batch_size: int,
    show_errors: int,
) -> dict[str, float | int]:
    """执行完整评估流程。"""
    gold_records, gold_duplicates = load_answers(gold_path, id_field, answer_field)
    pred_records, pred_duplicates = load_answers(pred_path, id_field, answer_field)

    gold_keys = set(gold_records)
    pred_keys = set(pred_records)
    missing_keys = sorted(gold_keys - pred_keys, key=_sort_key)
    extra_keys = sorted(pred_keys - gold_keys, key=_sort_key)
    eval_keys = sorted(gold_keys, key=_sort_key)

    logger.info("标准答案: %d 条，预测答案: %d 条", len(gold_records), len(pred_records))
    if gold_duplicates:
        logger.warning("标准答案存在重复 ID，已保留首次出现: %d 个", len(gold_duplicates))
    if pred_duplicates:
        logger.warning("预测答案存在重复 ID，已保留首次出现: %d 个", len(pred_duplicates))
    if missing_keys:
        logger.warning("预测缺失标准答案 ID: %d 个", len(missing_keys))
    if extra_keys:
        logger.warning("预测包含额外 ID: %d 个", len(extra_keys))

    references = [gold_records[key].answer for key in eval_keys]
    predictions = [
        pred_records[key].answer if key in pred_records else ""
        for key in eval_keys
    ]

    logger.info("计算 BERTScore F1: model=%s, device=%s, batch_size=%d",
                bert_model, device, batch_size)
    bert_f1_values = compute_bert_f1(
        predictions=predictions,
        references=references,
        model_type=bert_model,
        device=device,
        batch_size=batch_size,
    )

    items: list[EvalItem] = []
    for key, pred, ref, bert_f1 in zip(eval_keys, predictions, references, bert_f1_values):
        rouge_f1 = rouge1_f1(pred, ref)
        em = exact_match(pred, ref)
        final_score = 0.5 * bert_f1 + 0.25 * rouge_f1 + 0.25 * em
        items.append(EvalItem(
            id=gold_records[key].id,
            gold=ref,
            pred=pred,
            bert_f1=bert_f1,
            rouge1_f1=rouge_f1,
            em=em,
            final_score=final_score,
        ))

    if output_path:
        write_details(output_path, items)
        logger.info("评估明细已写入: %s", output_path)

    summary = build_summary(
        items=items,
        missing_count=len(missing_keys),
        extra_count=len(extra_keys),
        gold_duplicate_count=len(gold_duplicates),
        pred_duplicate_count=len(pred_duplicates),
    )
    print_summary(summary)
    print_error_examples(items, show_errors)
    return summary


def compute_bert_f1(
    predictions: list[str],
    references: list[str],
    model_type: str,
    device: str,
    batch_size: int,
) -> list[float]:
    """批量计算 BERTScore F1。"""
    if not predictions:
        return []

    _patch_tokenizer_for_bert_score()

    scores = [0.0] * len(predictions)
    valid_indices: list[int] = []
    valid_predictions: list[str] = []
    valid_references: list[str] = []

    for index, (prediction, reference) in enumerate(zip(predictions, references)):
        if not prediction and not reference:
            scores[index] = 1.0
        elif not prediction or not reference:
            scores[index] = 0.0
        else:
            valid_indices.append(index)
            valid_predictions.append(prediction)
            valid_references.append(reference)

    if not valid_predictions:
        return scores

    with torch.inference_mode():
        _, _, f1 = bert_score(
            cands=valid_predictions,
            refs=valid_references,
            model_type=model_type,
            device=device,
            batch_size=batch_size,
            verbose=False,
        )

    for index, value in zip(valid_indices, f1.cpu().tolist()):
        scores[index] = float(value)
    return scores


def _patch_tokenizer_for_bert_score() -> None:
    """兼容新版 transformers 与 bert-score 0.3.13。

    当前 transformers 版本的部分 tokenizer 不再暴露
    ``build_inputs_with_special_tokens``，但 bert-score 仍会调用该方法处理空句。
    """
    from transformers import PreTrainedTokenizerBase

    if hasattr(PreTrainedTokenizerBase, "build_inputs_with_special_tokens"):
        return

    def build_inputs_with_special_tokens(
        self: PreTrainedTokenizerBase,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
    ) -> list[int]:
        cls_token_id = self.cls_token_id
        sep_token_id = self.sep_token_id
        if cls_token_id is None or sep_token_id is None:
            return self.encode("", add_special_tokens=True)

        if token_ids_1 is None:
            return [cls_token_id] + list(token_ids_0) + [sep_token_id]
        return [cls_token_id] + list(token_ids_0) + [sep_token_id] + list(token_ids_1) + [sep_token_id]

    PreTrainedTokenizerBase.build_inputs_with_special_tokens = build_inputs_with_special_tokens


def write_details(output_path: Path, items: list[EvalItem]) -> None:
    """写出逐题评估 JSONL。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps({
                "id": item.id,
                "gold": item.gold,
                "pred": item.pred,
                "bert_f1": item.bert_f1,
                "rouge1_f1": item.rouge1_f1,
                "em": item.em,
                "final_score": item.final_score,
            }, ensure_ascii=False) + "\n")


def build_summary(
    items: list[EvalItem],
    missing_count: int,
    extra_count: int,
    gold_duplicate_count: int,
    pred_duplicate_count: int,
) -> dict[str, float | int]:
    """汇总整体指标。"""
    count = len(items)
    if count == 0:
        return {
            "count": 0,
            "missing": missing_count,
            "extra": extra_count,
            "gold_duplicates": gold_duplicate_count,
            "pred_duplicates": pred_duplicate_count,
            "bert_f1": 0.0,
            "rouge1_f1": 0.0,
            "exact_match": 0.0,
            "final_score": 0.0,
        }

    return {
        "count": count,
        "missing": missing_count,
        "extra": extra_count,
        "gold_duplicates": gold_duplicate_count,
        "pred_duplicates": pred_duplicate_count,
        "bert_f1": sum(item.bert_f1 for item in items) / count,
        "rouge1_f1": sum(item.rouge1_f1 for item in items) / count,
        "exact_match": sum(item.em for item in items) / count,
        "final_score": sum(item.final_score for item in items) / count,
    }


def print_summary(summary: dict[str, float | int]) -> None:
    """打印整体指标。"""
    print("\n=== Evaluation Summary ===")
    print(f"count          : {summary['count']}")
    print(f"missing        : {summary['missing']}")
    print(f"extra          : {summary['extra']}")
    print(f"gold_duplicates: {summary['gold_duplicates']}")
    print(f"pred_duplicates: {summary['pred_duplicates']}")
    print(f"bert_f1        : {summary['bert_f1']:.6f}")
    print(f"rouge1_f1      : {summary['rouge1_f1']:.6f}")
    print(f"exact_match    : {summary['exact_match']:.6f}")
    print(f"final_score    : {summary['final_score']:.6f}")


def print_error_examples(items: list[EvalItem], show_errors: int) -> None:
    """按 final_score 从低到高打印错误样例。"""
    if show_errors <= 0:
        return

    print(f"\n=== Worst {show_errors} Examples ===")
    for item in sorted(items, key=lambda x: x.final_score)[:show_errors]:
        print(
            f"[{item.id}] final={item.final_score:.4f} "
            f"bert={item.bert_f1:.4f} rouge1={item.rouge1_f1:.4f} em={item.em:.0f}"
        )
        print(f"  gold: {item.gold}")
        print(f"  pred: {item.pred}")


def _jieba_tokens(text: str) -> list[str]:
    """jieba 分词，并过滤空白 token。"""
    return [token.strip() for token in jieba.cut(text) if token.strip()]


def _sort_key(value: str) -> tuple[int, Any]:
    """让纯数字 ID 按数值排序，其余按字符串排序。"""
    if value.isdigit():
        return (0, int(value))
    return (1, value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估答案 JSONL")
    parser.add_argument("--gold", required=True, help="标准答案 JSONL")
    parser.add_argument("--pred", required=True, help="预测答案 JSONL")
    parser.add_argument("--output", default=None, help="逐题评估明细 JSONL")
    parser.add_argument("--id-field", default="id", help="ID 字段名")
    parser.add_argument("--answer-field", default="answer", help="答案字段名")
    parser.add_argument("--bert-model", default=DEFAULT_BERT_MODEL,
                        help=f"BERTScore 模型，默认 {DEFAULT_BERT_MODEL}")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="BERTScore 计算设备")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="BERTScore batch size")
    parser.add_argument("--show-errors", type=int, default=100,
                        help="展示 final_score 最低的样例数量，0 表示不展示")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logging.getLogger("jieba").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
    except Exception:
        pass

    evaluate(
        gold_path=Path(args.gold),
        pred_path=Path(args.pred),
        output_path=Path(args.output) if args.output else None,
        id_field=args.id_field,
        answer_field=args.answer_field,
        bert_model=args.bert_model,
        device=args.device,
        batch_size=args.batch_size,
        show_errors=args.show_errors,
    )


if __name__ == "__main__":
    main()
