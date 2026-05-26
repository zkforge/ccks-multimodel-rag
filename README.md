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

**适用场景**：专利/规范/说明书等图文混排技术文档的问答与知识抽取。

## 系统架构

```mermaid
flowchart TB
    subgraph Stage0["⓪ 微调（离线）"]
        TrainData["SFT 训练数据"] --> Swift["Swift SFT\nLoRA 微调"]
        Swift --> FTModel["Qwen2.5-VL-32B\n微调权重"]
    end

    subgraph Stage1["① 文档解析与切块"]
        PDF["📄 PDF 文档"] --> MinerU["MinerU CLI"]
        MinerU --> Chunker["SemanticChunker"]
        Chunker --> Chunks["文本/图文/表格块"]
    end

    subgraph Stage2["② 向量化与入库"]
        Chunks --> Embedder["Qwen3-VL-Embedding-2B\n三模态编码"]
        Embedder --> Milvus[("Milvus Lite\nHNSW · COSINE")]
    end

    subgraph Stage3["③ 混合检索"]
        Question["❓ 用户问题"] --> QVec["Query 向量化"]
        QVec --> Dense["Dense ANN"]
        Milvus --> BM25["本地 BM25"]
        Dense --> RRF["RRF 融合"]
        BM25 --> RRF
        Dense --> Results["候选结果集"]
        RRF --> Results
    end

    subgraph Stage4["④ 精排"]
        Results --> Reranker["Qwen3-VL-Reranker-2B\nCrossEncoder 精排"]
        Reranker --> TopK["Top-K 结果"]
    end

    subgraph Stage5["⑤ 答案生成"]
        TopK --> Ctx["上下文拼接\n（含检索到的图片）"]
        Ctx --> LLM["Qwen2.5-VL-32B"]
        FTModel -.->|"加载权重"| LLM
        LLM --> Answer["📝 短答案"]
    end

    subgraph Stage6["⑥ 评测"]
        Answer --> Eval["答案评测"]
        Gold["标准答案"] --> Eval
        Eval --> Score["综合得分"]
    end

    style Stage0 fill:#fff0e0,stroke:#ff8c00
    style Stage1 fill:#f0f4ff,stroke:#4a6cf7
    style Stage2 fill:#f0f4ff,stroke:#4a6cf7
    style Stage3 fill:#fff8e8,stroke:#d4a017
    style Stage4 fill:#f0fff0,stroke:#2e8b57
    style Stage5 fill:#fff0f5,stroke:#c71585
    style Stage6 fill:#f5f0ff,stroke:#6a5acd
```

### 流程说明

| 阶段 | 模块 | 核心组件 | 输入 → 输出 |
|------|------|----------|------------|
| ⓪ 微调 | Swift | LoRA 微调 | SFT 数据 → 微调权重 |
| ① 解析 | `src/parser/pdf_parser.py` | MinerU CLI | PDF → `{text, image, table}_chunks` |
| ① 切块 | `src/embedding/chunker.py` | SemanticChunker | parsed.json → chunks.json |
| ② 向量化 | `src/embedding/embedder.py` | Qwen3-VL-Embedding-2B | chunks → 2048-dim 向量 |
| ② 入库 | `src/retrieval/index_chunks.py` | MilvusStore | 向量 → Milvus Lite |
| ③ 检索 | `src/retrieval/search.py` | Retriever | query → Dense / Hybrid |
| ③ 融合 | `src/retrieval/fusion.py` | BM25 + RRF | 双路排序 → 融合结果 |
| ④ 精排 | `src/retrieval/reranker.py` | Qwen3-VL-Reranker-2B | 候选结果 → 精排 Top-K |
| ⑤ 生成 | `src/generation/qwen_vl_generator.py` | Qwen2.5-VL-32B | 上下文 + 图片 → 短答案 |
| ⑥ 评测 | `src/evaluation/evaluate_answers.py` | BERTScore + ROUGE + EM | 答案对 → 综合得分 |

### 检索模式

| 模式 | 触发条件 | 流程 |
|------|----------|------|
| **Dense + Rerank** | 默认 | Dense → CrossEncoder 精排 → Top-K |
| **Hybrid + Rerank** | `--use-hybrid` | Dense + BM25 → RRF → CrossEncoder 精排 → Top-K |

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
    train_swift_sft.jsonl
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

单条推理（混合检索 + 精排）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --document CN216066157U.pdf \
  --question "导辊的冷却水通道如何设置？" \
  --use-hybrid \
  --use-reranker \
  --rrf-k 60 \
  --recall-top-k 20 \
  --top-k 6
```

批量评测：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
  --input-jsonl data/test/test.jsonl \
  --output-jsonl data/test/answers.jsonl \
  --use-hybrid \
  --use-reranker \
  --rrf-k 60 \
  --recall-top-k 20 \
  --top-k 6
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

## 附录

### Qwen2.5-VL-32B SFT 训练 (不在此项目中)

swift sft \
    --model $MODEL_NAME \
    --dataset data/train/train_swift_sft.jsonl \
    --train_type lora \
    --device_map auto \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --split_dataset_ratio 0.1 \
    --output_dir $OUTPUT_DIR \
    --resume_from_checkpoint output/lora_qwen25_vl_32b/v0-20260415-211146/checkpoint-100 \
    --num_train_epochs 5 \
    --lorap_lr_ratio 10 \
    --save_steps 10 \
    --eval_steps 10 \
    --save_total_limit 4 \
    --logging_steps 5 \
    --seed 42 \
    --learning_rate 1e-4 \
    --init_weights true \
    --lora_rank 8 \
    --lora_alpha 32 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-08 \
    --weight_decay 0.1 \
    --gradient_accumulation_steps 16 \
    --max_grad_norm 1 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --warmup_steps 0 \
    --gradient_checkpointing false \
    2>&1 | tee $EXPERIMENT_NAME.log 