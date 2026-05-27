# CCKS 多模态 RAG 实现计划

## 目标与约束

目标是在不使用 `data/test/answers.jsonl` 生成、筛选、纠错或人工修正答案的前提下，构建面向榜单高分的本地多模态问答系统。

已确认约束：

- 主模型使用本地微调并已合并权重的 `Qwen2.5-VL-32B`。绝对路径为：/home/zhoukai/code/project/ccks2025/output/merged_qwen25_vl_32b_ckpt220/
- 推理后端使用 vLLM OpenAI-compatible 服务。
- MinerU 使用命令行离线批处理，pipeline 只读取 MinerU 输出。
- 检索使用 Milvus Lite，本地持久化存储。
- 测试生成时只能使用 `data/test/test.jsonl` 和对应 PDF 解析结果。
- `data/test/answers.jsonl` 不进入生成链路；如使用，只能作为离线 sanity check，不能用于调参选择或逐题修正。
- 最终提交 JSONL 只包含数字类型 `id` 和 `answer`。

## 核心判断

该任务不能按纯文本 RAG 处理。测试集大量问题显式给出页码，并且依赖图、示意图、流程图或部件空间关系。题目中的页码是强信号，不能让向量检索决定目标页面。

主链路：

```text
题目页码直达 -> 目标页整图 -> 页内 MinerU 文本 -> 少量文档内补充检索 -> Qwen2.5-VL 生成短答案
```

Milvus 的定位是补充文本证据，而不是从全库寻找答案。

## 总体架构

```text
PDF
├── MinerU 离线解析
│   ├── page_text
│   └── block_text
├── PyMuPDF 渲染整页图
│   └── page_0007.jpg
├── Chunk 构建
│   ├── page_text chunk
│   └── block_text chunk
├── Embedding 批处理
│   └── BAAI/bge-m3
├── Milvus Lite
│   └── split + document 双重过滤
├── 规则路由
│   ├── page_spatial
│   ├── page_component
│   ├── page_flow
│   ├── text_qa
│   └── general_visual
└── vLLM / Qwen2.5-VL-32B
    └── 短答案生成与轻量后处理
```

## 数据与缓存目录

推荐目录：

```text
configs/
  default.yaml

work/
  mineru/
    train/CNxxxx.pdf/
    test/CNxxxx.pdf/
  pages/
    train/CNxxxx.pdf/page_0007.jpg
    test/CNxxxx.pdf/page_0007.jpg
  chunks/
    chunks.jsonl
  milvus/
    ccks_milvus_lite.db
  splits/
    train_docs.txt
    val_docs.txt
  runs/
    contract_fake/
      predictions.jsonl
      traces.jsonl
      metrics.json
      config.yaml
    real_smoke/
      predictions.jsonl
      traces.jsonl
      metrics.json
      config.yaml
    test_v1/
      predictions.jsonl
      submission.jsonl
      traces.jsonl
      config.yaml
```

业务层统一使用 1-based 页码。底层调用 PyMuPDF 或读取 MinerU 坐标时再做必要转换。

## MinerU 策略

MinerU 不由主推理 pipeline 直接调用。先通过独立 CLI 批处理任务离线解析 PDF，主 pipeline 仅读取输出。该批处理必须支持跳过已有有效输出、失败日志和只重跑失败文档，否则真实链路会被前置产物卡住。

约定读取优先级：

1. `content_list.json` / `middle.json`：提取 page、block、text、bbox。
2. `markdown.md`：必要时作为全文兜底输入。
3. `images/`：第一版不作为 VLM 输入，只保留给后续调试。

当前假设 MinerU 对全部 PDF 解析正常，不实现复杂解析兜底。但必须保留轻量检查：

- 每个 PDF 是否有 MinerU 解析目录。
- 每个问题指定页是否存在整页图片。
- 缺失项写入 `work/logs/parse_errors.jsonl`。

MinerU CLI 批处理的错误写入 `work/logs/mineru_parse_errors.jsonl`，页面证据读取和渲染阶段的缺失写入 `work/logs/parse_errors.jsonl`。

## 页面图像策略

有页码图题只输入目标页整图，不输入局部图块。

默认渲染配置：

- DPI：200。
- 格式：JPEG。
- 质量：90。
- 文件名：`page_0007.jpg`，使用 1-based 页码。

局部图块不进入第一版，后续只作为二阶段增强候选。

## Chunk 与检索设计

每个文档同时保留页级聚合与 block 小块：

```text
page_text:
  当前页 MinerU 文本合并，适合作为页内上下文

block_text:
  MinerU 文本块或相邻短块合并，适合向量检索与 rerank
```

Milvus collection 可以混放 train/test，但必须使用 `split + document` 双重过滤。

推荐 metadata：

```json
{
  "split": "test",
  "document": "CNxxxx.pdf",
  "page": 7,
  "chunk_id": "test:CNxxxx.pdf:p007:b003",
  "chunk_type": "block_text"
}
```

完整文本建议存入本地 `work/chunks/chunks.jsonl`，Milvus 只存 `chunk_id`、metadata 和向量，避免长文本字段限制。

检索规则：

- 有页码图题：页面由题目决定；Milvus 只在同一 `split + document` 内召回少量补充文本。
- 无页码文本题：在同一 `split + document` 内做 hybrid retrieval + reranker。
- 不允许跨文档检索。

实现顺序上先完成 dense Milvus 文档内检索，再单独完成 BM25/sparse 检索和 hybrid 合并。默认配置在早期保持 `retrieval.backend: dense`；Issue 06 完成后再把运行配置显式切到 `hybrid`。BM25/sparse 未完成前，不应在代码、日志或文档中声称该运行使用了 hybrid。

索引生命周期约定：

- `build_index --split train` 和 `build_index --split test` 默认 append/upsert 到同一套 chunk store、Milvus collection 和 BM25 index。
- `chunk_id` 必须全局唯一，至少包含 `split`、`document`、`page`、`chunk_type`、block 序号。
- 同一 `split + document` 重复构建必须幂等，不产生重复 chunk 或重复向量。
- train/test 共存时互不覆盖，检索仍必须按 `split + document` 过滤。
- chunk 构建只读取 PDF/MinerU 解析文本，不读取 `train.jsonl` 的 `answer` 字段。

## 模型选型

已确认选型：

```text
Generator/VLM: 本地微调 Qwen2.5-VL-32B
Serving: vLLM OpenAI-compatible /v1/chat/completions
Dense embedding: BAAI/bge-m3
Sparse retrieval: 中文分词 BM25，或 Milvus sparse 能力
Reranker: BAAI/bge-reranker-v2-m3
```

embedding 在预处理阶段对文档 chunk 批量计算并入库。推理阶段只计算 query embedding。

## 问题路由

第一版使用规则路由，不训练分类器。

路由类型：

```text
page_spatial:
  有“第 N 页” + 位置关系/相对于/位于/上方/下方/左侧/右侧
  输入：目标页整图 + 页内文本，retrieval top_k = 0 或 1
  输出：极短位置短语

page_component:
  有“第 N 页” + 哪个部件/编号/直接连接/影响哪个部件
  输入：目标页整图 + 页内文本 + 同文档 top-k 文本
  输出：部件名或编号+部件名

page_flow:
  流程图/步骤/前面/后面/下一步
  输入：目标页整图 + 页内文本
  输出：步骤名或顺序关系

text_qa:
  根据专利文本/根据文本/根据专利描述，通常无页码
  输入：同文档 hybrid retrieval + reranker top-k
  输出：一句短答案

general_visual:
  有页码但不属于上述类型
  输入：目标页整图 + 页内文本 + 少量补充检索
  输出：短答案
```

路由函数目标接口：

```python
route_question(question) -> {
    "type": "page_spatial",
    "page": 7,
    "needs_image": True,
    "retrieval_top_k": 1
}
```

## 生成与后处理

第一版所有题都走同一个 Qwen2.5-VL-32B 服务，包括纯文本题。

生成参数：

- `temperature = 0`
- `max_tokens = 128`
- 有限失败重试：最多 1 次

触发重试条件：

- 输出为空。
- 输出包含“无法确定”“不能确定”“未提及”。
- 输出超过 80 个中文字符。
- 对位置/部件题输出解释段落，例如包含“因为”“所以”“根据”“可以看出”。

后处理只做轻量规则化：

- 去掉“答案是：”“根据图中可知”等前缀。
- 截断多余解释，保留第一句或明确短语。
- 去掉“如图所示”“见图1”等引用性废话。
- 不基于测试答案做映射、替换或纠错。

## vLLM 服务约定

使用 OpenAI-compatible chat completions：

```text
POST /v1/chat/completions
```

推荐启动形式：

```bash
vllm serve /path/to/merged-checkpoint \
  --served-model-name ccks-qwen-vl \
  --tensor-parallel-size 4 \
  --limit-mm-per-prompt '{"image":1}' \
  --max-model-len 8192
```

先用 4 张 4090 跑通；如果吞吐或显存需要，再调整到 8 卡。

## 训练验证切分

用训练集按 document 做 80/20 切分：

```text
train_eval/
  train_docs: 80% 文档
  val_docs: 20% 文档
```

不能随机按 question 切分，因为同一 PDF 下多个问题高度相关，随机切分会造成验证分数虚高。

验证集只用于调 prompt、top-k、后处理和路由规则。测试答案不参与迭代。

## 实施阶段

### 阶段 0：项目脚手架

建立最小可安装项目、依赖、配置加载、JSONL IO 和 pytest 基础测试。后续 issue 不再重复决定依赖和包结构。

### 阶段 1：Pipeline Contract Runner

使用 fake/stub 后端跑通 pipeline 合同，输出 `predictions.jsonl`、`traces.jsonl`、`metrics.json` 和 `config.yaml`。该阶段不接 MinerU、Milvus 或真实 vLLM，也不称为 smoke。

成功标准：

- `predictions.jsonl` 只包含 `id` 和 `answer`。
- `traces.jsonl` 能回溯 route、page、retrieval、prompt、raw/final answer。
- test 模式或 fake 模式都不会读取 `data/test/answers.jsonl`。

### 阶段 2：MinerU 与页面证据

先用独立 MinerU CLI 批处理生成 `work/mineru/<split>/<document>/...`，再读取 MinerU 输出并渲染整页图。页码测试必须使用 3 页 synthetic PDF 验证第 2 页确实渲染为第 2 页，同时覆盖 MinerU 0-based 和 1-based 页码字段归一。

成功标准：

- MinerU 输出目录可校验、失败可重跑。
- 业务层页码统一为 1-based。
- `page_0007.jpg` 对应 PDF 物理第 7 页。
- 页面证据包含目标页整图和页内文本。

### 阶段 3：图题主链路

接入真实 vLLM，对有页码图题完成目标页整图问答。此阶段不做检索补充。

成功标准：

- vLLM 每个 prompt 最多 1 张图。
- 图题 trace 中包含 `image_path`。
- 失败重试和短答案后处理生效。

### 阶段 4：检索与文本题链路

先完成 dense Milvus 文档内检索，再完成 BM25/sparse 和 hybrid 合并，最后接入 reranker 与文本题生成。

成功标准：

- 所有检索都强制 `split + document` 过滤。
- hybrid 合并保留 dense/sparse 来源和分数。
- `text_qa` 不输入图片，只输入检索文本和问题。

### 阶段 5：图题补充检索

对有页码图题加入少量同文档补充文本。检索只能补充上下文，不能改变目标页。

成功标准：

- 显式页码始终来自问题。
- `page_spatial` 使用 0 或 1 条补充文本。
- `page_component` 可使用更多补充文本。

### 阶段 6：指标评估与切分

先实现可独立运行的 document-level split 和完整指标评估，使真实 smoke 与后续 val 运行复用同一套评估逻辑。

成功标准：

- train/val 按 document 切分且无重叠。
- 同一 document 下所有问题进入同一 split。
- 指标包含 EM、ROUGE-1、BERTScore 和 final_score。
- 支持按 route 分组统计。

### 阶段 7：真实 Smoke

选择 5 个 train 文档，使用真实 MinerU 输出、真实页图、真实 hybrid 索引和真实 vLLM 跑通完整链路。

真实 smoke 不能随机挑文档。应维护固定 smoke doc list，至少覆盖：

- 有页码图题。
- 无页码文本题 `text_qa`。
- 需要补充检索的 `page_component` 或“如果/影响哪个部件”类问题。

验收时 trace 中必须出现这些 route，否则 smoke 覆盖不足。

成功标准：

- 每个问题能找到 PDF 与目标页。
- 有页码题不存在 off-by-one。
- 每条请求能得到非空答案。
- 复用阶段 6 的评估脚本输出 EM、ROUGE-1、BERTScore 和 final_score。

### 阶段 8：Validation

对 train 的 20% val_docs 跑完整推理，按题型统计指标。

重点比较：

- 页图 + 页内文本。
- 页图 + 页内文本 + Milvus top3。
- 纯文本题 hybrid top5 + reranker。

根据验证集结果调整通用规则，不做逐题修正。

### 阶段 9：Test

固定配置后处理 test：

1. 解析全部 test 文档的 MinerU 输出。
2. 渲染全部所需页图。
3. 入 Milvus Lite。
4. 生成运行产物 `predictions.jsonl`。
5. 导出最终提交文件 `submission.jsonl`。
6. 做格式校验。

测试集 `answers.jsonl` 不参与生成、候选选择或纠错。

## 评估指标

第一版实现完整评估：

```python
final_score = 0.5 * bert_f1 + 0.25 * rouge1_f1 + 0.25 * em
```

指标定义：

- EM：轻量 normalize 后精确匹配，去空白和常见中英文标点。
- ROUGE-1 F1：使用 `jieba.cut()` 中文分词后计算 unigram overlap F1。
- BERTScore F1：使用 `bert-base-chinese`。

真实 smoke 和正式 val 应跑完整指标；如 BERTScore 加载耗时，fake contract runner 可以使用占位或关闭，但不得把 fake 分数用于模型选择。

## Trace 要求

每次运行保存：

```text
work/runs/<run_name>/
  predictions.jsonl
  submission.jsonl  # 仅 test 导出时需要
  traces.jsonl
  metrics.json
  config.yaml
```

`predictions.jsonl`：

```json
{"id": 1, "answer": "分离拉板"}
```

`submission.jsonl`：

```json
{"id": 1, "answer": "分离拉板"}
```

`predictions.jsonl` 是运行产物，`submission.jsonl` 是最终提交文件。test 导出时必须保证 `submission.jsonl` 顺序与 `data/test/test.jsonl` 一致。

`traces.jsonl`：

```json
{
  "id": 1,
  "split": "test",
  "document": "CNxxxx.pdf",
  "question": "...",
  "route": "page_component",
  "page": 7,
  "image_path": "work/pages/test/CNxxxx.pdf/page_0007.jpg",
  "retrieved_chunk_ids": ["..."],
  "raw_answer": "...",
  "final_answer": "...",
  "retry_count": 0,
  "latency_sec": 2.31
}
```

如果 prompt 过长，可以单独落文件，trace 中只保存 prompt 路径或摘要。

## 代码结构建议

```text
src/
  ccks_rag/
    data.py
    mineru_reader.py
    render_pages.py
    chunking.py
    embeddings.py
    milvus_store.py
    bm25_store.py
    hybrid_retriever.py
    reranker.py
    router.py
    prompts.py
    vllm_client.py
    postprocess.py
    evaluate.py
    pipeline.py

scripts/
  run_mineru.py
  prepare_data.py
  build_index.py
  create_split.py
  run_infer.py
  eval_predictions.py
  export_submission.py
  validate_submission.py
```

推荐命令形态：

```bash
python scripts/run_mineru.py --config configs/default.yaml --split train --limit-docs 5
python scripts/prepare_data.py --config configs/default.yaml --split train --limit-docs 5
python scripts/build_index.py --config configs/default.yaml --split train --limit-docs 5 --mode hybrid
python scripts/run_infer.py --config configs/default.yaml --input data/train/train.jsonl --doc-split train --doc-list configs/smoke_docs.txt --retrieval-mode hybrid --output-dir work/runs/real_smoke
python scripts/eval_predictions.py --config configs/default.yaml --pred work/runs/real_smoke/predictions.jsonl --gold data/train/train.jsonl
```

## 风险与后续优化

主要风险：

- MinerU 页码与 PDF 物理页码不一致。
- 页图渲染 DPI 不足，模型看不清小编号。
- 检索补充文本污染视觉判断。
- 后处理截断掉必要实体。
- vLLM 图像输入格式或模型服务参数不一致。

后续优化候选：

- 对低置信或失败样本使用 300 DPI 复跑。
- 引入局部图块作为二阶段增强。
- 针对 `page_spatial` 单独优化 prompt。
- 针对纯文本题增加更强文本 LLM 对照实验。
- 使用验证集错误分析调整 top-k 和 reranker 阈值。
