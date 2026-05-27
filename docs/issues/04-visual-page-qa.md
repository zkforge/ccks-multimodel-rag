# Issue 04: 单页图像问答接真实 vLLM

## 依赖

- Issue 01
- Issue 03
- 正在运行的 vLLM OpenAI-compatible 服务。

## 输入产物

- page evidence。
- vLLM 配置。

## 输出产物

- 图文题 prediction。
- 含 `image_path`、prompt 摘要和 vLLM latency 的 trace。

## 目标

完成有页码图题的第一条真实业务链路：问题路由 -> 页面证据包 -> 单图 prompt -> vLLM -> 后处理 -> prediction/trace。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_visual_page_qa.py::test_page_spatial_route_uses_image_and_no_or_little_retrieval`
- `tests/test_visual_page_qa.py::test_vllm_request_contains_one_image_content_part`
- `tests/test_visual_page_qa.py::test_retry_on_empty_or_explanation_answer`
- `tests/test_visual_page_qa.py::test_postprocess_removes_answer_prefix_and_references`

先运行：

```bash
pytest tests/test_visual_page_qa.py -q
```

预期：测试失败。

## 实现范围

- 实现 `router.py` 中图题规则。
- 实现 `prompts.py` 的图文 prompt。
- 实现 `vllm_client.py`：
  - `/v1/chat/completions`。
  - 纯文本和单图输入。
  - timeout、重试、错误上抛。
- 实现 `postprocess.py` 的短答案清洗。

## 验收

```bash
pytest tests/test_visual_page_qa.py -q
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --limit-docs 5 \
  --route-filter page_spatial,page_component,page_flow,general_visual \
  --output-dir work/runs/visual_page_qa
```

## 不做事项

- 不实现 Milvus 补充检索。
- 不做多图输入。
- 不做 self-consistency 或多采样投票。
