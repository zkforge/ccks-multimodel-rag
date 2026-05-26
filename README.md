# 工业技术文档多模态开放问答

## 速览

**项目定位**：面向不可编辑工业技术 PDF 的多模态开放问答系统，融合 OCR 文本、图纸与表格结构信息，支持中文问题的检索增强生成。

**核心亮点**：
- 多模态解析链路：低质扫描件的文字识别 + 版面结构解析 + 图文对齐。
- 混合检索：Dense 向量检索 + 本地 BM25 + RRF 融合，兼顾召回与精度。
- 生成可控：Qwen-VL / Qwen3-VL-Reranker。
- 本地化部署：Milvus Lite 本地向量库，无外部依赖，便于离线评测。

**指标口径（评测）**：
- 语义一致性：BERTScore F1
- 关键词覆盖：ROUGE-1 F1
- 精确匹配：Exact Match
- 综合分：$0.5\times\text{BERTScore} + 0.25\times\text{ROUGE-1} + 0.25\times\text{EM}$

**可补充的工程指标（建议在实验记录中维护）**：
- 召回质量：Recall@K / MRR（以问题-文档内正确片段为正例）
- 端到端耗时：检索耗时、视觉推理耗时、总延迟
- 资源占用：显存、内存、GPU 利用率

**适用场景**：专利/规范/说明书等图文混排技术文档的问答与知识抽取。

## 系统架构（简化）

```
[PDF 文档]
  |
  v
[解析与切块: OCR + 版面结构 + 图像切片]
  |
  v
[文本/图文块] --> [向量化 Embedding] --> [Milvus Lite]

[用户问题] --> [查询向量] --> [检索: Dense + BM25] --> [RRF 融合]
                              |
                              v
                    [可选精排: Qwen3-VL-Reranker]
                              |
                              v
                          [上下文拼接]
                              |
           [可选图片输入] --------------+----> [Qwen-VL 生成]
                                     |
                                     v
                                  [短答案输出]
```

## 任务描述

项目要求根据不可编辑的工业技术 PDF 文档回答开放式问题。任务难点包括：

- 图片型原始文档识别：PDF 可能不可编辑、分辨率低、格式复杂。
- 多模态信息融合：答案可能同时依赖文本、图纸、表格和页面位置关系。
- 领域知识推理：答案可能需要理解图纸结构、模块功能或机械原理。

## 数据布局

当前仓库数据整理为：

```text
data/
  train/
    train.jsonl
    documents/
  test/
    test.jsonl
    answers.jsonl
    documents/
```

## 向量存储

当前使用 Milvus Lite 本地文件存储。默认数据库文件为：

```text
data/milvus_lite/mmrag.db
```

完整入库示例：

```bash
python src/retrieval/index_chunks.py --reindex
```

如需指定其他存储位置，可传入：

```bash
python src/retrieval/index_chunks.py --milvus-uri ./data/milvus_lite/custom.db
```

## Qwen-VL 推理

单条问题推理，默认会先限定文档在 Milvus Lite 中检索文本上下文，再由 Qwen-VL 生成短答案：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --document CN216066157U.pdf \
  --question "根据专利描述，该装置的主要功能是什么？"
```

批量生成提交文件：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --input-jsonl data/test/test.jsonl \
  --output-jsonl data/test/answers_qwen_vl.jsonl
```

如需启用 Qwen3-VL-Reranker 对初召回结果精排，可扩大初召回后再取最终上下文：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --input-jsonl data/test/test.jsonl \
  --output-jsonl data/test/answers_qwen_vl_rerank.jsonl \
  --use-reranker \
  --recall-top-k 30 \
  --top-k 6 \
  --rerank-batch-size 1
```

如需启用文档内混合检索，可用 dense 向量检索和本地 BM25 排序做 RRF 融合：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --document CN216066157U.pdf \
  --question "导辊的冷却水通道如何设置？" \
  --use-hybrid \
  --rrf-k 60
```

如果要加入图片输入，可重复传入 `--image`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --document CN100342976C.pdf \
  --question "图中部件4相对于部件5的位置关系是？" \
  --image ./path/to/page_or_figure.jpg
```

## 数据样例

```json
{
  "id": "48707b8d6e06e49882a35dc67f5XXXXX",
  "question": "在文件中第7页的图片中，部件4相对于部件5在图片中的位置关系是？",
  "document": "CN100342976C.pdf",
  "answer": "部件4位于部件5的左侧"
}
```

## 结果提交

测试结果文件须为 JSONL 格式，每条数据只包含 `id` 和 `answer`。禁止对模型回答进行人工修正。

```json
{
  "id": "48707b8d6e06e49882a35dc67f5XXXXX",
  "answer": "部件4位于部件5的左侧"
}
```

## 评测指标

项目评测综合考虑三项指标：

| 指标名称 | 权重 |
| --- | --- |
| BERTScore F1 | 50% |
| ROUGE-1 F1 | 25% |
| Exact Match | 25% |

最终得分：

```python
final_score = 0.5 * bert_f1 + 0.25 * rouge1_f1 + 0.25 * em
```

## 实现注意事项

- 中文 ROUGE-1 计算需要分词，计划使用 `jieba.cut()` 对齐赛题说明。
- 答案应简洁准确，避免解释过程或输出引用字段。
