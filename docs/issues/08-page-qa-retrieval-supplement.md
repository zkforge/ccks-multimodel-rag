# Issue 08: 有页码图题的文本补充检索

## 依赖

- Issue 04
- Issue 05
- Issue 06

## 输入产物

- page evidence。
- hybrid retriever。
- vLLM 服务。

## 输出产物

- 带补充检索文本的图题 prediction 和 trace。

## 目标

在有页码图题中加入文档内补充文本。页面仍由题目页码决定，检索只补充说明书片段，不能改变目标页。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_page_retrieval_supplement.py::test_explicit_page_is_not_overridden_by_retrieval`
- `tests/test_page_retrieval_supplement.py::test_page_component_uses_page_text_and_topk_chunks`
- `tests/test_page_retrieval_supplement.py::test_page_spatial_uses_zero_or_one_retrieved_chunk`
- `tests/test_page_retrieval_supplement.py::test_retrieval_supplement_never_crosses_document`

先运行：

```bash
pytest tests/test_page_retrieval_supplement.py -q
```

预期：测试失败。

## 实现范围

- 图题 pipeline 接入 hybrid retriever。
- 按 route 控制 top-k。
- prompt 区分“目标页文本”和“补充检索文本”。
- trace 记录 `retrieved_chunk_ids`、`retrieval_top_k`、`page`。

## 验收

```bash
pytest tests/test_page_retrieval_supplement.py -q
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --limit-docs 5 \
  --output-dir work/runs/page_plus_retrieval
```

## 不做事项

- 不引入局部图块。
- 不让检索或 reranker 改变目标页。
- 不基于答案文件选择 top-k。
