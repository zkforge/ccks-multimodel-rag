# 工业技术文档多模态推理问答评测

## 官方页面与数据集
[CCKS2025-工业技术文档多模态推理问答评测](https://tianchi.aliyun.com/competition/entrance/532357)

[CCKS 2025 工业技术文档多模态推理问答评测数据集](https://github.com/HIT-ICES/IMDR)

## 流程图
```mermaid
flowchart TD
    A["原始数据<br/>data/train 和 data/test"] --> B["创建训练/验证文档划分<br/>scripts/create_split.py"]
    A --> C["MinerU 解析 PDF<br/>scripts/run_mineru.py"]
    C --> D["MinerU 结构化输出<br/>work/mineru/{split}/{document}"]
    D --> E["预渲染页面证据<br/>scripts/prepare_data.py"]
    E --> F["页面图与 page evidence<br/>work/pages 和 work/evidence"]
    D --> G["构建文本 chunk 与检索索引<br/>scripts/build_index.py"]
    G --> H["dense / BM25 索引<br/>work/chunks、work/milvus、work/bm25"]
    F --> I["RAG 推理<br/>scripts/run_infer.py"]
    H --> I
    J["vLLM OpenAI 兼容服务<br/>/v1/chat/completions"] --> I
    B --> K["验证集 doc-list<br/>work/splits/val_docs.txt"]
    K --> I
    I --> L["预测与 trace<br/>predictions.jsonl、traces.jsonl"]
    L --> M["验证集评估<br/>scripts/eval_predictions.py"]
    L --> N["测试集提交导出<br/>scripts/export_submission.py"]
    N --> O["提交校验<br/>scripts/validate_submission.py"]
    M --> P["metrics.json"]
    O --> Q["submission.jsonl"]
```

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

## 一键启动脚本

从零跑验证集闭环：

```bash
scripts/run_all.sh
```

跑测试集并导出提交：

```bash
scripts/run_all.sh --target test --retrieval-mode hybrid
```

如果已有 MinerU 输出、页面证据和索引，只跑推理：

```bash
scripts/run_all.sh --target val --no-mineru --no-prepare --no-index
```

如需脚本自动启动 vLLM，提供启动命令：

```bash
START_VLLM=1 VLLM_SERVE_CMD='.venv-vllm312/bin/vllm serve ...' scripts/run_all.sh --target val
```

## 模型微调

本项目使用 `swift sft` 对 `Qwen/Qwen2.5-VL-32B-Instruct` 进行 LoRA 微调。默认训练入口为：

```bash
bash scripts/train.sh
```

`scripts/train.sh` 的关键配置如下：

- 基座模型：`Qwen/Qwen2.5-VL-32B-Instruct`
- 训练数据：`data/train_swift_sft.jsonl`
- 微调方式：LoRA
- 训练轮数：`5`
- 学习率：`1e-4`
- LoRA 配置：`lora_rank=8`，`lora_alpha=32`
- 梯度累积：`gradient_accumulation_steps=16`
- 验证集比例：`split_dataset_ratio=0.1`

## 一、任务描述

本次工业技术文档多模态推理问答评测任务，具有三大挑战：

1. **图片型原始文档识别**：不可编辑的 PDF 文档难以准确识别数据，分辨率低，格式多样，内容复杂。

2. **多模态信息融合需求**：问题解答常需同时解析文本描述和技术图纸的多模态数据。

3. **复杂化领域知识推理**：答案常需通过图纸结构解析、模块功能理解或机械原理推导获得。

## 二、评测数据

1. 数据格式：本次评测以**JSONL 格式**提供样例集和评测集，并提供原始 PDF 文档集。

2. 数据用途：参赛队伍可将样例集数据用于模型微调训练，并自行从中划分出验证集。

3. 数据来源：本评测任务数据来源于国内发明专利开放数据。

## 三、数据样例

根据工业技术文档内容回答指定问题，评测任务为开放题问答。

### 复赛样例数据

```JSON

{
"id": "48707b8d6e06e49882a35dc67f5XXXXX",
"question": "在文件中第7页的图片中，部件4相对于部件5在图片中的位置关系是？",
"document": "CN100342976C.pdf",
"answer": "部件4位于部件5的左侧"
}
```

### 原始文档说明

本次评测的工业技术文档为不可编辑的 PDF 文档。

## 四、结果提交

**文件格式要求**：测试结果文件须为**JSONL 格式**，其中每条数据只需包含`id`（id 字段与问题中对应）和`answer`（字母大写）两个字段即可。

### 结果文件数据样例

```JSON

{
 "id": 1,
 "answer": "部件4位于部件5的左侧"
}
```

## 五、评测指标说明

### 评测

任务为开放式问答任务，评估模型对于复杂技术文档的理解和回答能力。评测综合考虑三项指标，各项指标权重如下：

| 指标名称             | 权重 |
| -------------------- | :--: |
| BERTScore（F1）      | 50%  |
| ROUGE-1（F1）        | 25%  |
| 精确匹配准确率（EM） | 25%  |

最终得分为三项指标的加权平均，计算公式如下：

$$
Final\ Score = 0.5 \times BERTScore(F1) + 0.25 \times ROUGE-1(F1) + 0.25 \times EM
$$

### 3. 各项指标计算方法

#### （1）BERTScore（F1）

- 核心原理：利用预训练语言模型（BERT）计算预测答案与标准答案的语义相似度。

- 评价指标：使用 F1-score，公式如下：

$$
BERT\text{-}F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}
$$

- 计算工具：使用`bert_score.score()`函数，调用示例如下：

  ```Python
  P, R, F1 = score(preds, refs, model_type="bert-base-chinese", lang="zh")
  ```

#### （2）ROUGE-1（F1）

- 核心原理：衡量预测结果与参考答案之间的**词级重合度**，采用 F1 分数作为评价方式。

- 计算公式：

$$
ROUGE\text{-}1\ F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}
$$

- 指标定义：

$$
Precision = \text{匹配词数} \div \text{预测词数}
$$
$$
Recall = \text{匹配词数} \div \text{标准答案词数}
$$

- 中文处理说明：
  - 所有中文文本需进行分词，使用`jieba.cut()`。

  - 文本标准化处理（如统一大小写、空格、全角标点等）用于提升评测稳定性。

#### （3）精确匹配（Exact Match, EM）

- 核心原理：指预测答案与标准答案**完全一致**的样本比例，是最严格的匹配方式。

- 计算公式：

$$
EM = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}(y_i=\hat{y}_i)
$$

- 计算规则：如果预测值与参考答案完全一致，则该样本得 1 分；否则为 0。所有样本的平均值即为最终 EM 得分。

### 4. 注意事项

1. 确保中文分词的一致性：评测系统使用 jieba 分词。预测结果中请勿引入非标准格式，如缩略词、停用词替换等。

2. 回答内容应简洁准确：避免冗长和啰嗦的回答，答案过长可能影响 ROUGE 和 EM 得分。

3. 输出格式必须合法：预测结果必须为合法的 JSONL 格式，每行包含字段 "id" 和 "answer"。