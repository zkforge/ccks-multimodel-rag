# Issue 09: 指标评估与 Document Split

## 依赖

- Issue 00
- Issue 01

## 输入产物

- `data/train/train.jsonl`
- 任意符合格式的 `predictions.jsonl`
- 可选 `traces.jsonl`

## 输出产物

- `work/splits/train_docs.txt`
- `work/splits/val_docs.txt`
- `metrics.json`

## 目标

先实现可独立运行的 document-level split 和完整指标评估，使真实 smoke 与后续 val 运行都能复用同一套评估逻辑。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_evaluation_metrics.py::test_document_split_has_no_overlap`
- `tests/test_evaluation_metrics.py::test_same_document_questions_stay_in_same_split`
- `tests/test_evaluation_metrics.py::test_metrics_include_em_rouge_bertscore_and_final_score`
- `tests/test_evaluation_metrics.py::test_metrics_grouped_by_route`
- `tests/test_evaluation_metrics.py::test_subset_predictions_evaluate_only_predicted_ids`
  - 默认允许 pred 是 gold 子集，只对预测到的 id 计分，并在 metrics 中记录 `gold_count`、`pred_count`、`missing_count`。
- `tests/test_evaluation_metrics.py::test_strict_mode_requires_exact_id_match`
  - `--strict-ids` 模式下 pred/gold id 必须完全一致。
- `tests/test_evaluation_metrics.py::test_extra_prediction_ids_fail`
  - pred 中出现 gold 不存在的 id 必须报错。
- `tests/test_evaluation_metrics.py::test_duplicate_prediction_ids_fail`
  - pred 中重复 id 必须报错。

单元测试中 BERTScore 允许 monkeypatch 成 deterministic scorer；正式运行使用 `bert-base-chinese`。

先运行：

```bash
pytest tests/test_evaluation_metrics.py -q
```

预期：测试失败。

## 实现范围

- 实现 document-level 80/20 split。
- 实现 EM normalize。
- 实现 jieba ROUGE-1 F1。
- 实现 `bert-base-chinese` BERTScore F1。
- 实现 `final_score = 0.5 * bert_f1 + 0.25 * rouge1_f1 + 0.25 * em`。
- 实现按 route 分组统计。
- 评估 id 合同：
  - 默认子集模式：按 prediction id 与 gold 交集评估；missing 只计数，不纳入均值。
  - strict 模式：prediction id 必须与 gold id 完全一致。
  - extra id 和 duplicate id 在两种模式下都直接失败。
- 实现 `scripts/create_split.py` 和 `scripts/eval_predictions.py`。

## 验收

```bash
pytest tests/test_evaluation_metrics.py -q
python scripts/create_split.py --config configs/default.yaml
python scripts/eval_predictions.py \
  --config configs/default.yaml \
  --pred work/runs/contract_fake/predictions.jsonl \
  --gold data/train/train.jsonl \
  --trace work/runs/contract_fake/traces.jsonl
```

## 不做事项

- 不运行真实 vLLM。
- 不按 question 随机切分。
- 不用 test answers 调参。
