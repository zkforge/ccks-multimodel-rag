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

## 完整运行流程

### 1. 安装依赖

推荐使用 `uv` 按锁文件安装：

```bash
uv sync --extra dev
```

如果不用 `uv`，可以使用可编辑安装：

```bash
python -m pip install -e ".[dev]"
```

MinerU 解析和 vLLM 服务通常还依赖本机 CUDA、模型权重和额外运行环境。请先确认 `configs/default.yaml` 中这些路径符合当前机器：

- `mineru.cli_command`
- `embedding.model_name`
- `reranker.model_name`
- `vllm.base_url`
- `vllm.model`

### 2. 准备训练/验证文档划分

该命令按 document 生成训练集内的 train/val 文档列表：

```bash
python scripts/create_split.py \
  --config configs/default.yaml
```

输出：

```text
work/splits/train_docs.txt
work/splits/val_docs.txt
```

### 3. 运行 MinerU 解析 PDF

推荐使用常驻 `mineru-api` 复用已加载的本地模型，避免每个 PDF 都重新启动 VLM。以下命令假设 CUDA 环境在 `.venv-vllm312`，本地模型配置在 `configs/mineru_local.json`，并从仓库根目录执行。

先启动 MinerU API：

```bash
MINERU_CONFIG="$PWD/configs/mineru_local.json"

env MINERU_MODEL_SOURCE=local \
  MINERU_TOOLS_CONFIG_JSON="$MINERU_CONFIG" \
  MINERU_API_MAX_CONCURRENT_REQUESTS=1 \
  .venv-vllm312/bin/mineru-api \
    --host 127.0.0.1 \
    --port 38652 \
    --enable-vlm-preload true
```

另开一个终端执行全量解析：

```bash
MINERU_CONFIG="$PWD/configs/mineru_local.json"
MINERU_CLI="env MINERU_MODEL_SOURCE=local MINERU_TOOLS_CONFIG_JSON=$MINERU_CONFIG .venv-vllm312/bin/mineru --api-url http://127.0.0.1:38652 -b hybrid-auto-engine"

.venv-vllm312/bin/python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split train \
  --cli-command "$MINERU_CLI"

.venv-vllm312/bin/python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split test \
  --cli-command "$MINERU_CLI"
```

如果需要重跑已存在输出：

```bash
.venv-vllm312/bin/python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split train \
  --force \
  --cli-command "$MINERU_CLI"
```

如果只重试失败文档：

```bash
.venv-vllm312/bin/python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split train \
  --retry-failed \
  --cli-command "$MINERU_CLI"
```

失败日志默认写入：

```text
work/logs/mineru_parse_errors.jsonl
```

### 4. 预渲染页面证据

页面证据用于带显式页码的问题。推理时也会按需构造页面证据，但全量预处理可以提前暴露缺失页和渲染错误。

训练集：

```bash
python scripts/prepare_data.py \
  --config configs/default.yaml \
  --split train \
  --input data/train/train.jsonl \
  --skip-missing-page
```

测试集：

```bash
python scripts/prepare_data.py \
  --config configs/default.yaml \
  --split test \
  --input data/test/test.jsonl \
  --skip-missing-page
```

验证集文档子集：

```bash
python scripts/prepare_data.py \
  --config configs/default.yaml \
  --split train \
  --input data/train/train.jsonl \
  --doc-list work/splits/val_docs.txt \
  --skip-missing-page
```

默认输出和页面缓存：

```text
work/evidence/<split>/page_evidence.jsonl
work/pages/<split>/<document>/page_*.jpeg
```

### 5. 构建检索索引

构建训练集 hybrid 索引：

```bash
python scripts/build_index.py \
  --config configs/default.yaml \
  --split train \
  --mode hybrid
```

追加构建测试集 hybrid 索引：

```bash
python scripts/build_index.py \
  --config configs/default.yaml \
  --split test \
  --mode hybrid
```

只构建验证集文档索引：

```bash
python scripts/build_index.py \
  --config configs/default.yaml \
  --split train \
  --doc-list work/splits/val_docs.txt \
  --mode hybrid
```

主要输出：

```text
work/chunks/chunks.jsonl
work/milvus/ccks_milvus_lite.db
work/bm25/bm25_index.pkl
```

注意：当前 dense store 使用 `pymilvus.MilvusClient` 写入本地 Milvus Lite collection，路径由 `database_path` 指定，collection 名称由 `collection_name` 指定；同一个 collection 可同时保存 train/test，不同 split 和 document 会在检索时过滤。BM25 稀疏检索直接使用 `rank-bm25` 的 `BM25Okapi`。

### 6. 启动 vLLM 服务

`scripts/run_infer.py` 调用的是 OpenAI 兼容 `/v1/chat/completions` 接口。服务名必须和 `configs/default.yaml` 的 `vllm.model` 一致。

本机当前使用 `.venv-vllm312` 启动 32B Qwen2.5-VL 合并权重，建议放在 tmux 后台运行：

```bash
tmux new-session -d -s ccks_vllm \
"cd /home/zhoukai/code/project/ccks-multimodel-rag && \
CUDA_VISIBLE_DEVICES=1,2,3,4 .venv-vllm312/bin/vllm serve \
/home/zhoukai/code/project/ccks2025/output/merged_qwen25_vl_32b_ckpt220/ \
--served-model-name ccks-qwen-vl \
--tensor-parallel-size 4 \
--limit-mm-per-prompt '{\"image\":1}' \
--max-model-len 12288 \
--host 127.0.0.1 \
--port 8000 \
2>&1 | tee work/logs/vllm_serve312.log"
```

如果使用不同地址或模型名，请同步修改：

```yaml
vllm:
  base_url: http://127.0.0.1:8000/v1
  model: ccks-qwen-vl
```

检查服务是否就绪：

```bash
curl http://127.0.0.1:8000/v1/models
```

查看 vLLM 请求进度和日志：

```bash
grep -c 'POST /v1/chat/completions HTTP/1.1.*200 OK' work/logs/vllm_serve312.log
tail -f work/logs/vllm_serve312.log
tmux attach -t ccks_vllm
```

`scripts/run_infer.py` 默认会逐条追加写入 `predictions.jsonl` 和 `traces.jsonl`，并每 10 条打印一次进度。可用 `--progress-every N` 调整打印间隔；如需恢复为结束后统一落盘，可加 `--no-incremental-write`。

### 7. 验证集推理与评估

在训练集的验证文档子集上推理：

```bash
.venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/val_docs.txt \
  --retrieval-mode hybrid \
  --output-dir work/runs/val_hybrid
```

断点续跑：

```bash
.venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/val_docs.txt \
  --retrieval-mode hybrid \
  --resume \
  --output-dir work/runs/val_hybrid
```

只跑某类路由，便于定位问题：

```bash
.venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/val_docs.txt \
  --retrieval-mode hybrid \
  --route-filter page_spatial,page_component \
  --output-dir work/runs/val_visual_only
```

评估验证集：

```bash
.venv-vllm312/bin/python scripts/eval_predictions.py \
  --config configs/default.yaml \
  --pred work/runs/val_hybrid/predictions.jsonl \
  --gold data/train/train.jsonl \
  --trace work/runs/val_hybrid/traces.jsonl \
  --doc-list work/splits/val_docs.txt \
  --strict-ids \
  --output work/runs/val_hybrid/metrics.json
```

### 8. 训练子集推理与评估

训练集切分后，`work/splits/train_docs.txt` 对应训练子集，`work/splits/val_docs.txt` 对应验证子集。当前切分下训练子集约 478 个问题，验证子集约 122 个问题。

训练子集推理：

```bash
.venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/train_docs.txt \
  --retrieval-mode hybrid \
  --resume \
  --output-dir work/runs/train_hybrid
```

训练子集评估：

```bash
.venv-vllm312/bin/python scripts/eval_predictions.py \
  --config configs/default.yaml \
  --pred work/runs/train_hybrid/predictions.jsonl \
  --gold data/train/train.jsonl \
  --trace work/runs/train_hybrid/traces.jsonl \
  --doc-list work/splits/train_docs.txt \
  --strict-ids \
  --output work/runs/train_hybrid/metrics.json
```

如果希望验证集跑完后自动接训练子集，可用后台 watcher：

```bash
nohup bash -lc '
while pgrep -f "scripts/run_infer.py .*work/runs/val_hybrid" >/dev/null; do
  sleep 60
done

CUDA_VISIBLE_DEVICES=0 .venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/train_docs.txt \
  --retrieval-mode hybrid \
  --resume \
  --output-dir work/runs/train_hybrid

CUDA_VISIBLE_DEVICES=0 .venv-vllm312/bin/python scripts/eval_predictions.py \
  --config configs/default.yaml \
  --pred work/runs/train_hybrid/predictions.jsonl \
  --gold data/train/train.jsonl \
  --trace work/runs/train_hybrid/traces.jsonl \
  --doc-list work/splits/train_docs.txt \
  --strict-ids \
  --output work/runs/train_hybrid/metrics.json
' > work/logs/train_infer_eval.log 2>&1 &
```

### 9. 全量测试集推理

测试集没有可用答案文件，推理命令不读取 `data/test/answers.jsonl`。

```bash
.venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/test/test.jsonl \
  --doc-split test \
  --retrieval-mode hybrid \
  --output-dir work/runs/test_hybrid
```

断点续跑：

```bash
.venv-vllm312/bin/python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/test/test.jsonl \
  --doc-split test \
  --retrieval-mode hybrid \
  --resume \
  --output-dir work/runs/test_hybrid
```

输出：

```text
work/runs/test_hybrid/predictions.jsonl
work/runs/test_hybrid/traces.jsonl
work/runs/test_hybrid/metrics.json
work/runs/test_hybrid/config.yaml
```

### 10. 导出并校验提交文件

导出提交：

```bash
.venv-vllm312/bin/python scripts/export_submission.py \
  --input data/test/test.jsonl \
  --pred work/runs/test_hybrid/predictions.jsonl \
  --output work/runs/test_hybrid/submission.jsonl
```

校验字段、id 顺序和 trace 覆盖：

```bash
.venv-vllm312/bin/python scripts/validate_submission.py \
  --input data/test/test.jsonl \
  --submission work/runs/test_hybrid/submission.jsonl \
  --trace work/runs/test_hybrid/traces.jsonl
```

提交文件每行只包含：

```json
{"id": 1, "answer": "答案文本"}
```

### 11. 本地质量检查

代码改动后运行：

```bash
pytest -q
python -m compileall -q src scripts
```

Markdown 改动后可检查空白错误：

```bash
git diff --check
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

### 一键顺序参考

以下是从零开始跑完整 train/val/test 的顺序。实际运行前请先确认模型、MinerU 和 vLLM 配置可用。

```bash
uv sync --extra dev

python scripts/create_split.py --config configs/default.yaml

MINERU_CONFIG="$PWD/configs/mineru_local.json"
MINERU_CLI="env MINERU_MODEL_SOURCE=local MINERU_TOOLS_CONFIG_JSON=$MINERU_CONFIG .venv-vllm312/bin/mineru --api-url http://127.0.0.1:38652 -b hybrid-auto-engine"

# 在另一个终端先启动：
# env MINERU_MODEL_SOURCE=local MINERU_TOOLS_CONFIG_JSON="$MINERU_CONFIG" MINERU_API_MAX_CONCURRENT_REQUESTS=1 \
#   .venv-vllm312/bin/mineru-api --host 127.0.0.1 --port 38652 --enable-vlm-preload true

.venv-vllm312/bin/python scripts/run_mineru.py --config configs/default.yaml --split train --cli-command "$MINERU_CLI"
.venv-vllm312/bin/python scripts/run_mineru.py --config configs/default.yaml --split test --cli-command "$MINERU_CLI"

python scripts/prepare_data.py --config configs/default.yaml --split train --input data/train/train.jsonl --skip-missing-page
python scripts/prepare_data.py --config configs/default.yaml --split test --input data/test/test.jsonl --skip-missing-page

python scripts/build_index.py --config configs/default.yaml --split train --mode hybrid
python scripts/build_index.py --config configs/default.yaml --split test --mode hybrid

# 启动 vLLM：
tmux new-session -d -s ccks_vllm \
"cd /home/zhoukai/code/project/ccks-multimodel-rag && \
CUDA_VISIBLE_DEVICES=1,2,3,4 .venv-vllm312/bin/vllm serve \
/home/zhoukai/code/project/ccks2025/output/merged_qwen25_vl_32b_ckpt220/ \
--served-model-name ccks-qwen-vl \
--tensor-parallel-size 4 \
--limit-mm-per-prompt '{\"image\":1}' \
--max-model-len 12288 \
--host 127.0.0.1 \
--port 8000 \
2>&1 | tee work/logs/vllm_serve312.log"

curl http://127.0.0.1:8000/v1/models

.venv-vllm312/bin/python scripts/run_infer.py --config configs/default.yaml --input data/train/train.jsonl --doc-split train --doc-list work/splits/val_docs.txt --retrieval-mode hybrid --resume --output-dir work/runs/val_hybrid
.venv-vllm312/bin/python scripts/eval_predictions.py --config configs/default.yaml --pred work/runs/val_hybrid/predictions.jsonl --gold data/train/train.jsonl --trace work/runs/val_hybrid/traces.jsonl --doc-list work/splits/val_docs.txt --strict-ids --output work/runs/val_hybrid/metrics.json

.venv-vllm312/bin/python scripts/run_infer.py --config configs/default.yaml --input data/train/train.jsonl --doc-split train --doc-list work/splits/train_docs.txt --retrieval-mode hybrid --resume --output-dir work/runs/train_hybrid
.venv-vllm312/bin/python scripts/eval_predictions.py --config configs/default.yaml --pred work/runs/train_hybrid/predictions.jsonl --gold data/train/train.jsonl --trace work/runs/train_hybrid/traces.jsonl --doc-list work/splits/train_docs.txt --strict-ids --output work/runs/train_hybrid/metrics.json

.venv-vllm312/bin/python scripts/run_infer.py --config configs/default.yaml --input data/test/test.jsonl --doc-split test --retrieval-mode hybrid --resume --output-dir work/runs/test_hybrid
.venv-vllm312/bin/python scripts/export_submission.py --input data/test/test.jsonl --pred work/runs/test_hybrid/predictions.jsonl --output work/runs/test_hybrid/submission.jsonl
.venv-vllm312/bin/python scripts/validate_submission.py --input data/test/test.jsonl --submission work/runs/test_hybrid/submission.jsonl --trace work/runs/test_hybrid/traces.jsonl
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

如果已有 MinerU 输出、页面证据和索引，只跑推理：

```bash
scripts/run_all.sh --target val --no-mineru --no-prepare --no-index
```

如需脚本自动启动 vLLM，提供启动命令：

```bash
START_VLLM=1 VLLM_SERVE_CMD='.venv-vllm312/bin/vllm serve ...' scripts/run_all.sh --target val
```
