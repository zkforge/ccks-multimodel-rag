# Issue 11: Train/Val 全量验证运行

## 依赖

- Issue 10

## 输入产物

- 可运行的真实推理链路。
- `work/splits/train_docs.txt`
- `work/splits/val_docs.txt`

## 输出产物

- `work/runs/val_v1/predictions.jsonl`
- `work/runs/val_v1/traces.jsonl`
- `work/runs/val_v1/metrics.json`

## 目标

对 val_docs 运行完整推理，按题型统计指标，用于调 prompt、top-k、后处理和路由规则。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_validation_run.py::test_val_run_uses_doc_list_only`
  - 只运行 `work/splits/val_docs.txt` 中的文档。
- `tests/test_validation_run.py::test_val_run_outputs_predictions_traces_and_metrics`
- `tests/test_validation_run.py::test_val_run_metrics_include_route_breakdown`
- `tests/test_validation_run.py::test_val_run_never_reads_test_answers`

先运行：

```bash
pytest tests/test_validation_run.py -q
```

预期：测试失败。

## 实现范围

- 完善 `run_infer.py --doc-list`。
- 对 val_docs 跑完整推理。
- 调用 Issue 09 的评估模块输出总分和分 route 指标。

## 验收

```bash
pytest tests/test_validation_run.py -q
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/val_docs.txt \
  --output-dir work/runs/val_v1
python scripts/eval_predictions.py \
  --config configs/default.yaml \
  --pred work/runs/val_v1/predictions.jsonl \
  --gold data/train/train.jsonl \
  --trace work/runs/val_v1/traces.jsonl
```

## 不做事项

- 不用 test answers 调参。
- 不为单条验证样本写特例规则。
