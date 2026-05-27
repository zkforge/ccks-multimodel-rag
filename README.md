# 工业技术文档多模态开放问答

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

## 本地模型下载

推荐使用 ModelScope 提前下载 embedding 和 reranker 模型，避免运行时访问 Hugging Face：

```bash
python -m pip install -U modelscope

python - <<'PY'
from modelscope import snapshot_download

snapshot_download(
    "BAAI/bge-m3",
    local_dir="models/embedding/bge-m3",
    ignore_patterns=["onnx/*", "imgs/*", "*.jpg", "*.webp"],
    max_workers=2,
)

snapshot_download(
    "AI-ModelScope/bge-reranker-v2-m3",
    local_dir="models/reranker/bge-reranker-v2-m3",
    ignore_patterns=["onnx/*", "imgs/*", "*.jpg", "*.webp"],
    max_workers=2,
)
PY
```

下载后可在 `configs/default.yaml` 中改为本地路径：

```yaml
embedding:
  model_name: models/embedding/bge-m3
  batch_size: 32
  normalize: true
  device: cuda

reranker:
  model_name: models/reranker/bge-reranker-v2-m3
  batch_size: 16
  device: cuda
```

## 实现注意事项

- 中文 ROUGE-1 计算需要分词，计划使用 `jieba.cut()` 对齐赛题说明。
- 答案应简洁准确，避免解释过程或输出引用字段。

## 完整运行流程

下面命令默认在仓库根目录执行，配置文件使用 `configs/default.yaml`。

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

解析训练文档：

```bash
python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split train
```

解析测试文档：

```bash
python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split test
```

如果需要重跑已存在输出：

```bash
python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split train \
  --force
```

如果只重试失败文档：

```bash
python scripts/run_mineru.py \
  --config configs/default.yaml \
  --split train \
  --retry-failed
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

注意：当前 dense store 是本地 JSONL 风格持久化实现，路径沿用 `database_path` 配置名；同一个索引文件可同时保存 train/test，不同 split 和 document 会在检索时过滤。

### 6. 启动 vLLM 服务

`scripts/run_infer.py` 调用的是 OpenAI 兼容 `/v1/chat/completions` 接口。服务名必须和 `configs/default.yaml` 的 `vllm.model` 一致。

示例：

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/local/qwen-vl-model \
  --served-model-name ccks-qwen-vl \
  --host 127.0.0.1 \
  --port 8000
```

如果使用不同地址或模型名，请同步修改：

```yaml
vllm:
  base_url: http://127.0.0.1:8000/v1
  model: ccks-qwen-vl
```

### 7. 验证集推理与评估

在训练集的验证文档子集上推理：

```bash
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/train/train.jsonl \
  --doc-split train \
  --doc-list work/splits/val_docs.txt \
  --retrieval-mode hybrid \
  --output-dir work/runs/val_hybrid
```

断点续跑：

```bash
python scripts/run_infer.py \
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
python scripts/run_infer.py \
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
python scripts/eval_predictions.py \
  --config configs/default.yaml \
  --pred work/runs/val_hybrid/predictions.jsonl \
  --gold data/train/train.jsonl \
  --trace work/runs/val_hybrid/traces.jsonl \
  --doc-list work/splits/val_docs.txt \
  --strict-ids \
  --output work/runs/val_hybrid/metrics.json
```

### 8. 全量测试集推理

测试集没有可用答案文件，推理命令不读取 `data/test/answers.jsonl`。

```bash
python scripts/run_infer.py \
  --config configs/default.yaml \
  --input data/test/test.jsonl \
  --doc-split test \
  --retrieval-mode hybrid \
  --output-dir work/runs/test_hybrid
```

断点续跑：

```bash
python scripts/run_infer.py \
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

### 9. 导出并校验提交文件

导出提交：

```bash
python scripts/export_submission.py \
  --input data/test/test.jsonl \
  --pred work/runs/test_hybrid/predictions.jsonl \
  --output work/runs/test_hybrid/submission.jsonl
```

校验字段、id 顺序和 trace 覆盖：

```bash
python scripts/validate_submission.py \
  --input data/test/test.jsonl \
  --submission work/runs/test_hybrid/submission.jsonl \
  --trace work/runs/test_hybrid/traces.jsonl
```

提交文件每行只包含：

```json
{"id": 1, "answer": "答案文本"}
```

### 10. 本地质量检查

代码改动后运行：

```bash
pytest -q
python -m compileall -q src scripts
```

Markdown 改动后可检查空白错误：

```bash
git diff --check
```

### 一键顺序参考

以下是从零开始跑完整 train/val/test 的顺序。实际运行前请先确认模型、MinerU 和 vLLM 配置可用。

```bash
uv sync --extra dev

python scripts/create_split.py --config configs/default.yaml

python scripts/run_mineru.py --config configs/default.yaml --split train
python scripts/run_mineru.py --config configs/default.yaml --split test

python scripts/prepare_data.py --config configs/default.yaml --split train --input data/train/train.jsonl --skip-missing-page
python scripts/prepare_data.py --config configs/default.yaml --split test --input data/test/test.jsonl --skip-missing-page

python scripts/build_index.py --config configs/default.yaml --split train --mode hybrid
python scripts/build_index.py --config configs/default.yaml --split test --mode hybrid

python scripts/run_infer.py --config configs/default.yaml --input data/train/train.jsonl --doc-split train --doc-list work/splits/val_docs.txt --retrieval-mode hybrid --output-dir work/runs/val_hybrid
python scripts/eval_predictions.py --config configs/default.yaml --pred work/runs/val_hybrid/predictions.jsonl --gold data/train/train.jsonl --trace work/runs/val_hybrid/traces.jsonl --doc-list work/splits/val_docs.txt --strict-ids --output work/runs/val_hybrid/metrics.json

python scripts/run_infer.py --config configs/default.yaml --input data/test/test.jsonl --doc-split test --retrieval-mode hybrid --output-dir work/runs/test_hybrid
python scripts/export_submission.py --input data/test/test.jsonl --pred work/runs/test_hybrid/predictions.jsonl --output work/runs/test_hybrid/submission.jsonl
python scripts/validate_submission.py --input data/test/test.jsonl --submission work/runs/test_hybrid/submission.jsonl --trace work/runs/test_hybrid/traces.jsonl
```
