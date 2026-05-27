# Issue 01: Pipeline Contract Runner

## 依赖

- Issue 00

## 输入产物

- 可加载配置。
- JSONL IO。
- fake evidence/retriever/generator。

## 输出产物

- `work/runs/<run_name>/predictions.jsonl`
- `work/runs/<run_name>/traces.jsonl`
- `work/runs/<run_name>/metrics.json`
- `work/runs/<run_name>/config.yaml`

## 目标

建立使用 fake/stub 后端的 pipeline 合同闭环。该 issue 不叫 smoke，也不接真实 MinerU、Milvus 或 vLLM；它只保证后续真实组件接入时的输入输出合同稳定。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_pipeline_contract.py::test_contract_runner_writes_predictions_traces_and_metrics`
  - 注入 fake 组件。
  - 断言输出目录包含四类产物。
  - 断言 `predictions.jsonl` 每行只有 `id` 和 `answer`，且 `id` 是数字。
- `tests/test_pipeline_contract.py::test_trace_contains_debug_contract`
  - 断言 trace 至少包含 `id`、`split`、`document`、`question`、`route`、`raw_answer`、`final_answer`、`retry_count`。
- `tests/test_pipeline_contract.py::test_contract_runner_does_not_read_test_answers`
  - monkeypatch 文件读取，如果访问 `data/test/answers.jsonl` 则失败。

先运行：

```bash
pytest tests/test_pipeline_contract.py -q
```

预期：测试失败。

## 实现范围

- 实现 pipeline 编排入口，支持依赖注入 fake 组件。
- 实现运行目录创建、配置快照、prediction/trace 写出。
- 实现最小规则路由、最小后处理、最小指标占位。
- 创建脚本 `scripts/run_infer.py` 的 fake 模式。

## 验收

```bash
pytest tests/test_pipeline_contract.py -q
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --limit-docs 5 \
  --backend fake \
  --output-dir work/runs/contract_fake
```

## 不做事项

- 不接 MinerU。
- 不接 Milvus。
- 不接真实 vLLM。
- 不做真实 smoke。
