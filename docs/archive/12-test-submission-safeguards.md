# Issue 12: Test 推理与 Submission 保护

## 依赖

- Issue 11

## 输入产物

- 固定后的配置。
- test MinerU 输出、页图、索引。
- 正在运行的 vLLM 服务。

## 输出产物

- `work/runs/test_v1/predictions.jsonl`
- `work/runs/test_v1/submission.jsonl`
- `work/runs/test_v1/traces.jsonl`

## 目标

运行 test 全量推理。`predictions.jsonl` 是运行产物，`submission.jsonl` 是最终提交文件；两者格式都只包含数字 `id` 和 `answer`。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_submission.py::test_submission_contains_only_numeric_id_and_answer`
- `tests/test_submission.py::test_test_inference_refuses_to_read_answers_file`
- `tests/test_submission.py::test_resume_skips_completed_ids`
- `tests/test_submission.py::test_submission_order_matches_input_order`
- `tests/test_submission.py::test_trace_saved_for_each_submission_row`

先运行：

```bash
pytest tests/test_submission.py -q
```

预期：测试失败。

## 实现范围

- 完善 test 模式。
- 实现 resume。
- 实现 `scripts/export_submission.py` 和 `scripts/validate_submission.py`。
- 强制 test 模式禁止读取 `data/test/answers.jsonl`。
- 保存最终配置快照和 trace。

## 验收

```bash
pytest tests/test_submission.py -q
python scripts/run_mineru.py --config configs/default.yaml --split test
python scripts/prepare_data.py --config configs/default.yaml --split test
python scripts/build_index.py --config configs/default.yaml --split test --mode hybrid
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/test/test.jsonl \
  --doc-split test \
  --output-dir work/runs/test_v1
python scripts/export_submission.py \
  --input data/test/test.jsonl \
  --pred work/runs/test_v1/predictions.jsonl \
  --output work/runs/test_v1/submission.jsonl
python scripts/validate_submission.py \
  --input data/test/test.jsonl \
  --submission work/runs/test_v1/submission.jsonl \
  --trace work/runs/test_v1/traces.jsonl
```

## 不做事项

- 不计算 test 分数作为调参依据。
- 不基于 test answer 做替换、筛选、多答案选择或人工纠错。
- 不在 test id 上写特例规则。
