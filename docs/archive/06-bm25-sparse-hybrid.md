# Issue 06: BM25/Sparse 文档内检索与 Hybrid 合并

## 依赖

- Issue 05

## 输入产物

- `work/chunks/chunks.jsonl`
- dense 检索结果。

## 输出产物

- BM25/sparse 索引。
- hybrid retriever：dense top-k + sparse top-k 合并去重。

## 目标

补齐真正的 hybrid retrieval。若该 issue 未完成，系统只能称为 Dense Retrieval + Rerank，不能在文档和配置中声称使用 hybrid。

完成该 issue 后，真实 smoke、val 和 test 运行才允许把检索模式切换为 `hybrid`。默认配置可以继续保持 `dense`，由命令行 `--mode hybrid` 或运行配置覆盖。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_hybrid_retrieval.py::test_bm25_index_filters_by_split_and_document`
- `tests/test_hybrid_retrieval.py::test_hybrid_merges_dense_and_sparse_without_duplicate_chunk_ids`
- `tests/test_hybrid_retrieval.py::test_hybrid_keeps_source_scores_for_trace`
- `tests/test_hybrid_retrieval.py::test_chinese_tokenization_uses_jieba`
- `tests/test_hybrid_retrieval.py::test_rebuild_same_document_is_idempotent`
  - 同一 `split + document` 重复构建 BM25/sparse 索引不会重复。
- `tests/test_hybrid_retrieval.py::test_train_and_test_sparse_indexes_coexist`
  - train/test 共存时不会互相覆盖。

先运行：

```bash
pytest tests/test_hybrid_retrieval.py -q
```

预期：测试失败。

## 实现范围

- 实现 `bm25_store.py` 或等价 sparse 检索模块。
- 使用 `jieba` 中文分词。
- 实现 hybrid 合并与去重。
- trace 记录 dense/sparse 来源和分数。
- 明确 BM25 索引生命周期：
  - 默认 append/upsert。
  - `chunk_id` 去重。
  - 只在显式 `--rebuild-split` 时删除目标 split。

## 验收

```bash
pytest tests/test_hybrid_retrieval.py -q
python scripts/build_index.py --config configs/default.yaml --split train --limit-docs 5 --mode hybrid
python scripts/build_index.py --config configs/default.yaml --split test --limit-docs 5 --mode hybrid
```

## 不做事项

- 不实现生成。
- 不做 reranker。
- 不跨文档召回。
