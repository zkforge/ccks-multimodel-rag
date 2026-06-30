<div align="center">

# 📄 IMDR
### 工业技术文档多模态推理问答评测 — CCKS 2025

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Badge"/>
  <img src="https://img.shields.io/badge/MinerU-PDF%20Parser-FF6F00?style=for-the-badge" alt="MinerU Badge"/>
  <img src="https://img.shields.io/badge/vLLM-Inference-76B900?style=for-the-badge" alt="vLLM Badge"/>
  <img src="https://img.shields.io/badge/Qwen2.5--VL-32B-6366FF?style=for-the-badge" alt="Qwen Badge"/>
  <img src="https://img.shields.io/badge/LoRA-SFT-E91E63?style=for-the-badge" alt="LoRA Badge"/>
  <img src="https://img.shields.io/badge/Milvus-Hybrid%20Retrieval-00B4D8?style=for-the-badge" alt="Milvus Badge"/>
</p>

---

面向不可编辑 PDF、图文混排和领域推理三大挑战，构建 **MinerU 解析 + 混合检索 + 多模态 RAG + LoRA 微调** 的完整闭环方案。

[官方评测页面](https://tianchi.aliyun.com/competition/entrance/532357) · [数据集仓库](https://github.com/HIT-ICES/IMDR)

</div>

## 🌟 核心特性

<div align="center">

<table>
<tr>
<td width="25%" align="center">
<b>📄 图片型 PDF 解析</b><br/>
MinerU 结构化提取
</td>
<td width="25%" align="center">
<b>🔍 混合检索索引</b><br/>
Dense + BM25 双路召回
</td>
<td width="25%" align="center">
<b>🧠 多模态 RAG 推理</b><br/>
页面图 + 文本 chunk 融合
</td>
<td width="25%" align="center">
<b>🔧 LoRA 微调加速</b><br/>
Qwen2.5-VL-32B SFT
</td>
</tr>
</table>

</div>

- **MinerU 解析**：将不可编辑 PDF 转为结构化文本与页面图，突破 OCR 识别瓶颈。
- **预渲染页面证据**：为每页生成 `page evidence` 图，供多模态模型直接读取图文混排内容。
- **Dense + BM25 混合检索**：构建 Milvus 向量索引与 BM25 词频索引，双路召回覆盖语义与关键词匹配。
- **vLLM 推理服务**：OpenAI 兼容接口，支持多模态推理的批量高效推理。
- **LoRA 微调**：在 `Qwen2.5-VL-32B-Instruct` 上 5 轮 LoRA SFT，强化领域回答质量。

## 🏗️ 系统流程架构

```mermaid
graph TD
    A["📦 原始数据"] --> B["✂️ 数据划分"]
    A --> C["⚙️ MinerU 解析"]

    C --> D["📋 MinerU 结构化输出"]
    D --> E{"🔨 预处理路径?"}

    E -->|视觉证据| F["🖼️ 预渲染页面证据"]
    F --> G["📄 页面图与 evidence"]
    E -->|文本检索| H["🧱 构建 chunk 与索引"]
    H --> I["🔎 dense / BM25 索引"]

    B --> J["📝 验证集 doc-list"]

    G --> K["🤖 RAG 推理"]
    I --> K
    J --> K
    L["⚡ vLLM 推理服务"] --> K

    K --> M{"📊 输出目标?"}
    M -->|验证集| N["✅ 验证集评估"]
    M -->|测试集| O["📤 提交导出"]

    N --> P["📈 metrics.json"]
    O --> Q["🔍 提交校验"]
    Q --> R["📦 submission.jsonl"]

    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style C fill:#ff6b35,stroke:#d84315,stroke-width:2px,color:#fff
    style E fill:#fff2cc,stroke:#d6a300,stroke-width:2px
    style K fill:#4caf50,stroke:#2e7d32,stroke-width:3px,color:#fff
    style L fill:#9c27b0,stroke:#6a1b9a,stroke-width:2px,color:#fff
    style M fill:#fff2cc,stroke:#d6a300,stroke-width:2px
    style Q fill:#ff9800,stroke:#ef6c00,stroke-width:2px,color:#fff
```

## 📊 评测指标

<div align="center">

| 指标名称 | 权重 | 说明 |
| --- | :---: | --- |
| BERTScore（F1） | **50%** | 预训练语言模型计算语义相似度 |
| ROUGE-1（F1） | **25%** | 词级重合度，中文使用 jieba 分词 |
| 精确匹配准确率（EM） | **25%** | 预测答案与标准答案完全一致的比例 |

</div>

最终得分 = 0.5 × BERTScore(F1) + 0.25 × ROUGE-1(F1) + 0.25 × EM

<details>
<summary><b>各指标计算公式</b></summary>

### BERTScore（F1）

利用预训练语言模型计算预测答案与标准答案的语义相似度：

$$BERT\text{-}F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}$$

```Python
P, R, F1 = score(preds, refs, model_type="bert-base-chinese", lang="zh")
```

### ROUGE-1（F1）

衡量词级重合度，中文使用 `jieba.cut()` 分词：

$$Precision = \text{匹配词数} \div \text{预测词数}$$

$$Recall = \text{匹配词数} \div \text{标准答案词数}$$

$$ROUGE\text{-}1\ F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}$$

### 精确匹配（Exact Match, EM）

$$EM = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}(y_i=\hat{y}_i)$$

预测值与参考答案完全一致得 1 分，否则 0 分；所有样本平均值即为最终 EM 得分。

</details>

> [!NOTE]
> 回答应简洁准确，避免冗长影响 ROUGE 和 EM；输出必须为合法 JSONL 格式，每行含 `"id"` 和 `"answer"`。

## 🛠️ 技术栈

<div align="center">

| 层级 | 技术 |
| --- | --- |
| PDF 解析 | MinerU |
| 文本分块与索引 | Milvus Lite（dense）、BM25（sparse） |
| 多模态推理 | Qwen2.5-VL-32B-Instruct、vLLM |
| 模型微调 | ms-swift、LoRA SFT |
| 评估 | BERTScore、ROUGE-1、EM（bert-base-chinese + jieba） |

</div>

## 🚀 快速开始

### 数据布局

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

### 一键启动脚本

从零跑验证集闭环：

```bash
scripts/run_all.sh
```

跑测试集并导出提交：

```bash
scripts/run_all.sh --target test --retrieval-mode hybrid
```

已有 MinerU 输出、页面证据和索引，只跑推理：

```bash
scripts/run_all.sh --target val --no-mineru --no-prepare --no-index
```

> [!WARNING]
> 脚本运行前需手动启动 vLLM 推理服务。

### 模型微调

使用 `swift sft` 对 `Qwen/Qwen2.5-VL-32B-Instruct` 进行 LoRA 微调：

```bash
bash scripts/train.sh
```

<details>
<summary><b>训练配置详情</b></summary>

| 参数 | 值 |
| --- | --- |
| 基座模型 | Qwen/Qwen2.5-VL-32B-Instruct |
| 训练数据 | data/train_swift_sft.jsonl |
| 微调方式 | LoRA |
| 训练轮数 | 5 |
| 学习率 | 1e-4 |
| LoRA 配置 | lora_rank=8, lora_alpha=32 |
| 梯度累积 | gradient_accumulation_steps=16 |
| 验证集比例 | split_dataset_ratio=0.1 |

</details>

## 📝 任务与数据

### 任务挑战

本次工业技术文档多模态推理问答评测具有三大挑战：

1. **图片型原始文档识别**：不可编辑 PDF 分辨率低、格式多样、内容复杂。
2. **多模态信息融合需求**：问题解答常需同时解析文本描述和技术图纸。
3. **复杂化领域知识推理**：答案常需通过图纸结构解析、模块功能理解或机械原理推导获得。

### 复赛样例数据

```json
{
  "id": "48707b8d6e06e49882a35dc67f5XXXXX",
  "question": "在文件中第7页的图片中，部件4相对于部件5在图片中的位置关系是？",
  "document": "CN100342976C.pdf",
  "answer": "部件4位于部件5的左侧"
}
```

### 结果提交格式

```json
{
  "id": 1,
  "answer": "部件4位于部件5的左侧"
}
```

每条数据只需包含 `id` 和 `answer`（字母大写）两个字段。
