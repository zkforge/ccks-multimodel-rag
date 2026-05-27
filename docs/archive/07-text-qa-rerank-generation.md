# Issue 07: 文本题 Rerank + 生成闭环

## 依赖

- Issue 01
- Issue 05
- Issue 06

## 输入产物

- hybrid retriever。
- vLLM 服务。

## 输出产物

- `text_qa` prediction 和 trace。

## 目标

完成无页码文本题链路：指定文档内 hybrid retrieval -> reranker -> 纯文本 prompt -> 同一个 Qwen2.5-VL 服务生成短答案。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_text_qa.py::test_text_qa_route_does_not_require_image`
- `tests/test_text_qa.py::test_text_qa_retrieves_only_current_document_chunks`
- `tests/test_text_qa.py::test_reranker_reorders_candidates_before_prompt`
- `tests/test_text_qa.py::test_text_qa_prediction_is_short_answer`

先运行：

```bash
pytest tests/test_text_qa.py -q
```

预期：测试失败。

## 实现范围

- 完善 `router.py` 的 `text_qa` 规则。
- 实现 `reranker.py`，支持 `BAAI/bge-reranker-v2-m3` 和 fake reranker。
- 实现文本题 prompt。
- 接入 hybrid retrieval、rerank top-k 和纯文本 vLLM 调用。

## 验收

```bash
pytest tests/test_text_qa.py -q
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --limit-docs 5 \
  --route-filter text_qa \
  --output-dir work/runs/text_qa
```

## 不做事项

- 不引入第二个文本 LLM。
- 不跨文档检索。
- 不用测试答案调 prompt。
