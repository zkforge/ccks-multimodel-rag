# Issue 05: Dense Milvus Lite 文档内检索

## 依赖

- Issue 03

## 输入产物

- MinerU page/block 文本。

## 输出产物

- `work/chunks/chunks.jsonl`
- `work/milvus/ccks_milvus_lite.db`
- 文档内 dense retriever。

## 目标

实现 MinerU chunk 构建、bge-m3 embedding 入库和文档内 dense 召回。检索必须按 `split + document` 双重过滤。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_dense_retrieval.py::test_chunk_schema_contains_split_document_page_and_type`
- `tests/test_dense_retrieval.py::test_retrieval_filters_by_split_and_document`
- `tests/test_dense_retrieval.py::test_page_text_and_block_text_both_created`
- `tests/test_dense_retrieval.py::test_text_loaded_from_chunk_store_by_chunk_id`
- `tests/test_dense_retrieval.py::test_rebuild_same_document_is_idempotent`
  - 同一 `split + document` 重复构建不会产生重复 chunk 或重复向量。
- `tests/test_dense_retrieval.py::test_train_and_test_builds_append_without_overwrite`
  - 先 build train 再 build test，两个 split 的 chunk 都存在。
- `tests/test_dense_retrieval.py::test_chunk_id_is_globally_unique`
  - `chunk_id` 至少包含 `split`、`document`、`page`、`chunk_type`、block 序号。
- `tests/test_dense_retrieval.py::test_chunking_never_reads_answer_field`
  - 构造带有唯一 `answer` 哨兵词的 question JSONL。
  - 断言 chunk store 和 Milvus metadata 中不包含该哨兵词。

测试中 embedding 使用 deterministic fake embedding，避免下载模型。

先运行：

```bash
pytest tests/test_dense_retrieval.py -q
```

预期：测试失败。

## 实现范围

- 实现 `chunking.py`。
- 实现 `embeddings.py`，支持真实 `BAAI/bge-m3` 和 fake embedding。
- 实现 `milvus_store.py`。
- 实现 `scripts/build_index.py`。
- 明确索引生命周期：
  - 默认 append/upsert 到同一个 chunk store 和 Milvus collection。
  - 对同一 `split + document` 重复构建幂等。
  - `--rebuild-split` 或 `--force` 才允许删除目标 split 的旧索引。
  - 不允许静默覆盖另一个 split。

## 验收

```bash
pytest tests/test_dense_retrieval.py -q
python scripts/build_index.py --config configs/default.yaml --split train --limit-docs 5 --mode dense
python scripts/build_index.py --config configs/default.yaml --split test --limit-docs 5 --mode dense
python scripts/build_index.py --config configs/default.yaml --split train --limit-docs 5 --mode dense
```

## 不做事项

- 不声称已经实现 hybrid。
- 不实现 BM25/sparse。
- 不调用 vLLM。
- 不让检索决定有页码图题的目标页面。
- 不读取 `train.jsonl` 的 `answer` 字段构建索引。
