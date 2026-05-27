# Issue 10: 真实端到端 Smoke

## 依赖

- Issue 02
- Issue 03
- Issue 04
- Issue 05
- Issue 06
- Issue 07
- Issue 08
- Issue 09

## 输入产物

- 固定 smoke doc list 中 train 文档的 MinerU 输出。
- 页图缓存。
- hybrid 索引。
- 正在运行的 vLLM 服务。
- 完整评估模块。

## 输出产物

- `work/runs/real_smoke/predictions.jsonl`
- `work/runs/real_smoke/traces.jsonl`
- `work/runs/real_smoke/metrics.json`

## 目标

这是 PLANS 中的真实 smoke：使用真实 MinerU 输出、真实页图、真实 hybrid 检索和真实 vLLM，对固定 smoke doc list 跑通完整链路。doc list 不能随机生成，必须覆盖有页码图题、无页码文本题、需要补充检索的图题。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_real_smoke_contract.py::test_real_smoke_requires_real_artifacts`
  - 缺少 MinerU、页图、索引或 vLLM 配置时应明确失败。
- `tests/test_real_smoke_contract.py::test_real_smoke_outputs_all_required_files`
  - 对 fake real-artifact 运行，断言输出 predictions/traces/metrics/config。
- `tests/test_real_smoke_contract.py::test_real_smoke_metrics_are_complete`
  - 断言 metrics 包含 EM、ROUGE-1、BERTScore 和 final_score。
- `tests/test_real_smoke_contract.py::test_real_smoke_doc_list_covers_required_routes`
  - 固定 smoke doc list 对应问题必须覆盖 `page_spatial` 或 `page_component`、`text_qa`、以及带补充检索的 route。
- `tests/test_real_smoke_contract.py::test_real_smoke_trace_contains_required_routes`
  - 真实运行后的 trace 中必须出现上述 route，否则验收失败。

先运行：

```bash
pytest tests/test_real_smoke_contract.py -q
```

预期：测试失败。

## 实现范围

- 增加 `scripts/run_real_smoke.py` 或 `run_infer.py --real-smoke`。
- 增加 `configs/smoke_docs.txt` 或等价固定 doc list。
- 检查真实依赖产物是否存在。
- 跑固定 smoke doc list 的完整链路。
- 输出完整指标。

## 验收

```bash
pytest tests/test_real_smoke_contract.py -q
python scripts/run_real_smoke.py --config configs/default.yaml --doc-list configs/smoke_docs.txt
```

## 不做事项

- 不全量跑 val。
- 不全量跑 test。
- 不把 fake contract runner 称为 smoke。
