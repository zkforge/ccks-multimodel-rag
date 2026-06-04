这个项目是一个面向工业专利 PDF 的多模态 RAG 流水
  线，但当前的“检索”本质上是文本检索；多模态发生在视觉问答阶段，即把整页 PDF 渲染图作为图片输入给 Qwen-VL/vLLM。图片本身没有做 embedding，也没有图像向量库检索。

  项目定位

  项目名是 ccks-multimodel-rag，目标是回答工业技术文档中的开放式问题。输入是不可编辑或复杂版式 PDF，问题来自 JSONL，每条大致包含：

  {"id": 1, "document": "CN114347086A.pdf", "question": "...", "answer": "..."}

  当前数据规模我查到是：

  - 训练问题：600 条，data/train/train.jsonl
  - 测试问题：3502 条，data/test/test.jsonl
  - 训练 PDF：177 个
  - 测试 PDF：1010 个

  整体流程是：

  1. 用 MinerU 解析 PDF，得到文本块、页码、bbox 等结构化结果。
  2. 把 MinerU 结果转成文本 chunk。
  3. 对 chunk 建 dense 向量索引，可选同时建 BM25 稀疏索引。
  4. 推理时先对问题做规则路由。
  5. 文本题走文本 RAG。
  6. 带页码的图纸/流程/部件题走视觉 QA：传整页图片，同时附带页文本和少量检索文本。
  7. 调 vLLM OpenAI 兼容接口生成答案。
  8. 后处理清洗成短答案。
  9. 写 predictions.jsonl、traces.jsonl、metrics.json、submission.jsonl。

  主要入口：

  - 配置：configs/default.yaml
  - 推理主流程：src/ccks_rag/pipeline.py
  - 建索引脚本：scripts/build_index.py
  - 推理脚本：scripts/run_infer.py

  PDF 解析与 chunk 构建

  PDF 不是直接喂给模型，也不是直接 embedding。先由 MinerU 解析：

  - 训练 PDF 在 data/train/documents
  - 测试 PDF 在 data/test/documents
  - MinerU 输出在 work/mineru/<split>/<document>

  MinerU 输出读取逻辑在 src/ccks_rag/mineru_reader.py。它优先找：

  1. content_list.json
  2. *content_list.json
  3. middle.json
  4. *middle.json
  5. markdown.md
  6. *.md

  读取后统一成：

  PageBlock(
      page: int,
      text: str,
      block_id: str | None,
      bbox: list[float] | None
  )

  页码会被规范成 1-based。也就是说业务问题里的“第 10 页”对应 PDF 第 10 页，底层 PyMuPDF 渲染时才转成 0-based。

  chunk 构建在 src/ccks_rag/chunking.py。每个文档每页会生成两类文本 chunk：

  1. page_text

     一整页所有文本块拼起来：

     block1
     block2
     block3
     ...

  2. block_text

     每个 MinerU 文本块单独作为一个 chunk。默认 min_block_chars: 10，太短的块会跳过。

  chunk schema 是：

  {
    "chunk_id": "...",
    "split": "train" | "test",
    "document": "xxx.pdf",
    "page": 10,
    "chunk_type": "page_text" | "block_text",
    "text": "...",
    "block_id": "..."
  }

  chunk_id 格式类似：

  train:CN114347086A.pdf:p0010:block_text:0003

  注意：索引只来自 MinerU 解析出的 PDF 文本，不会把训练答案字段塞进索引。测试里也专门验证了 answer 不进入 chunk。

  Embedding 怎么做

  embedding 封装在 src/ccks_rag/embeddings.py。

  配置里默认是：

  embedding:
    model_name: models/embedding/bge-m3
    batch_size: 32
    normalize: true
    device: cuda

  实际代码使用 sentence_transformers.SentenceTransformer：

  SentenceTransformer(model_name, device=device)

  调用：

  model.encode(
      texts,
      normalize_embeddings=True,
      convert_to_numpy=True,
      show_progress_bar=False,
  )

  所以当前 embedding 是文本 embedding。默认模型是本地 models/embedding/bge-m3，README 里也推荐用 ModelScope 下载 BAAI/bge-m3 到本地。

  一个细节：配置里有 embedding.batch_size: 32，但当前 SentenceTransformerEmbedding.embed_texts() 没有把 batch_size 传给 model.encode()。所以 batch size 在配置里存在，但当前实现没有生效。

  dense 相似度是余弦相似度。因为配置里 normalize=true，理论上向量已归一化，但代码仍然显式计算 cosine：

  score = cosine_similarity(query_vector, chunk_vector)

  dense store 是 Milvus 吗

  配置里写的是：

  retrieval:
    dense_backend: milvus_lite
    database_path: work/milvus/ccks_milvus_lite.db

  但 README 和代码都说明：当前 dense store 是一个本地 JSONL 风格的轻量向量库，不是真正的 Milvus Collection。实现文件叫 src/ccks_rag/milvus_store.py，接口按 Milvus 语义设计，方便以后替换。

  写入时：

  1. 对 chunks 逐条 embedding。
  2. 每条记录保存原始 chunk 字段。
  3. 额外保存 vector。
  4. 写到 retrieval.database_path 指向的文件。

  检索时：

  1. 对 query 做 embedding。
  2. 从本地 store 读取所有记录。
  3. 强制过滤：

     row["split"] == split
     row["document"] == document

  4. 只在当前 PDF 内算余弦相似度。
  5. 按 score 降序取 top_k。

  这点很重要：它不是全库跨文档召回。每个问题输入里本来就有 document 字段，检索被限制在这个 PDF 内。

  BM25 怎么做

  BM25 实现在 src/ccks_rag/bm25_store.py。

  建索引时：

  1. 对 chunk.text 分词。
  2. 优先用 jieba.cut()。
  3. 如果没装 jieba，fallback 到英文数字串 + 中文单字切分。
  4. 用 pickle 存到 work/bm25/bm25_index.pkl。

  BM25 检索同样强制过滤：

  split == 当前 split
  document == 当前 PDF

  BM25 打分是项目自己实现的 Okapi BM25 公式，不是直接调用 rank-bm25 包，虽然依赖里有 rank-bm25。

  检索是如何发生的

  核心发生在 src/ccks_rag/pipeline.py 的 run_one()：

  route = route_question(question)

  evidence = self.retriever.retrieve(
      question=question,
      split=split,
      document=document,
      top_k=int(route["retrieval_top_k"]),
  )

  也就是说每个问题都会先路由，然后按照 route 里的 retrieval_top_k 去检索。

  如果配置 retrieval.backend 是 dense：

  query -> bge-m3 embedding -> 当前 PDF 内 dense cosine search -> top_k chunks

  如果运行时传了 --retrieval-mode hybrid，或者配置改成 hybrid：

  query
    -> dense 检索 top 20
    -> BM25 检索 top 20
    -> 按 chunk_id 去重合并
    -> dense score + sparse score
    -> 排序
    -> 截断到 route 要求的 top_k

  hybrid 合并逻辑：

  row["source_scores"] = {"dense": ..., "sparse": ...}
  row["sources"] = ["dense", "sparse"]
  row["score"] = sum(source_scores)

  这里没有做 score normalization。dense cosine 分数和 BM25 分数直接相加，所以 BM25 分数尺度可能影响排序。这是当前实现的真实行为。

  仅文本检索吗

  是的，检索层面当前仅文本检索。

  更准确地说：

  - dense 检索：query 文本 embedding vs chunk 文本 embedding
  - BM25 检索：query 文本 token vs chunk 文本 token
  - reranker：query 文本和 chunk 文本 pair
  - 没有图片 embedding
  - 没有 CLIP/多模态向量检索
  - 没有表格结构单独索引
  - 没有 OCR bbox 空间检索
  - 没有页面截图向量检索

  但是视觉题会用图片。图片不是被检索出来的，而是由问题里的显式页码定位出来的整页截图。

  问题路由

  路由在 src/ccks_rag/router.py，是纯规则，不是模型分类器。

  先用正则找：

  第 N 页

  支持阿拉伯数字和中文数字，比如“第10页”“第十页”。

  如果没有显式页码：

  Route("text_qa", page=None, needs_image=False, retrieval_top_k=5)

  如果有页码，则进入视觉类路由：

  1. 包含“位置关系 / 相对于 / 上方 / 下方 / 左侧 / 右侧 / 正上方 / 正下方”

     page_spatial, needs_image=True, retrieval_top_k=1

  2. 包含“哪个部件 / 编号 / 直接连接 / 影响 / 连接到 / 部件”

     page_component, needs_image=True, retrieval_top_k=3

  3. 包含“流程 / 步骤 / 前面 / 后面 / 下一步 / 顺序”

     page_flow, needs_image=True, retrieval_top_k=1

  4. 其他带页码问题

     general_visual, needs_image=True, retrieval_top_k=2

  所以项目的问题大致分为：

  - text_qa：纯文本问答
  - page_spatial：页面空间关系题
  - page_component：部件/编号/连接/影响题
  - page_flow：流程/步骤顺序题
  - general_visual：其他带页码视觉题

  top-k 怎么设计

  这里要区分“配置里写的 top-k”和“实际代码生效的 top-k”。

  配置里有：

  retrieval:
    dense_top_k: 20
    bm25_top_k: 20
    rerank_top_k: 5
    page_visual_top_k: 1
    page_component_top_k: 3
    text_qa_top_k: 5

  实际生效情况：

  1. dense_top_k: 20

     hybrid 模式下生效。先从 dense 召回 20 个候选。

  2. bm25_top_k: 20

     hybrid 模式下生效。先从 BM25 召回 20 个候选。

  3. rerank_top_k: 5

     文本 QA 阶段生效。TextQA.answer() 会把检索结果再用 cross encoder rerank，然后取前 5 个放进 prompt。

  4. text_qa_top_k: 5

     配置里有，但当前代码没有直接读取它。文本检索 top_k 实际来自 router 里的硬编码：

     text_qa -> retrieval_top_k = 5

     所以效果上也是 5，但不是从 YAML 读出来的。

  5. page_visual_top_k: 1

     配置里有，但当前代码没有直接读取。page_spatial 和 page_flow 的 top_k 是 router 硬编码 1。

  6. page_component_top_k: 3

     配置里有，但当前代码没有直接读取。page_component 的 top_k 是 router 硬编码 3。

  实际链路可总结为：

  text_qa:
    检索 top 5 -> rerank top 5 -> 5 段文本上下文

  page_spatial:
    检索 top 1 -> 不 rerank -> 目标页图片 + 目标页文本 + 1 段补充检索文本

  page_component:
    检索 top 3 -> 不 rerank -> 目标页图片 + 目标页文本 + 3 段补充检索文本

  page_flow:
    检索 top 1 -> 不 rerank -> 目标页图片 + 目标页文本 + 1 段补充检索文本

  general_visual:
    检索 top 2 -> 不 rerank -> 目标页图片 + 目标页文本 + 2 段补充检索文本

  hybrid 模式下再多一层：

  先 dense 20 + BM25 20，合并排序后，再截成上面的 5/1/3/1/2。

  reranker 怎么做

  reranker 在 src/ccks_rag/reranker.py。

  配置：

  reranker:
    model_name: models/reranker/bge-reranker-v2-m3
    batch_size: 16
    device: cuda

  实际代码用：

  sentence_transformers.CrossEncoder(model_name, device=device)

  输入 pair：

  (question, candidate["text"])

  输出 rerank_score，按分数降序取 rerank_top_k。

  注意：当前 reranker 只用于 text_qa。视觉 QA 的补充文本不 rerank，直接使用检索器返回的顺序。

  另一个细节：配置里 reranker.batch_size 当前也没有传给 CrossEncoder.predict()，所以配置存在但没有生效。

  文本 QA 上下文怎么塞给模型

  文本 QA 在 src/ccks_rag/text_qa.py，prompt 构造在 src/ccks_rag/prompts.py。

  流程：

  1. 问题路由为 text_qa。
  2. 检索当前 PDF 内 top 5 chunk。
  3. 用 cross encoder rerank，取 top 5。
  4. 每个 chunk 文本变成一个上下文：

     [上下文1]
     检索文本：
     ...

     [上下文2]
     检索文本：
     ...

  5. 每段上下文最多 900 字符，超过截断并加 ...。
  6. 拼成 prompt：

  【任务】根据给定的专利文档内容回答问题。
  【约束】
  1. 只依据给定文档中的信息回答，不要臆测。
  2. 仅输出最终答案，不要输出分析过程。
  3. 答案尽量简短、准确。
  [上下文1]
  检索文本：
  ...

  [上下文2]
  检索文本：
  ...
  请你在分析专利内容后，回答我的问题：
  【我的问题】【...】
  【输出】
  请只输出一行最终答案：

  7. 调 vLLM chat/completions，文本模式没有图片。
  8. 清洗答案。

  视觉 QA 上下文怎么塞给模型

  视觉 QA 在 src/ccks_rag/visual_qa.py，页面证据在 src/ccks_rag/evidence.py。

  视觉题一定要求问题里有显式页码。比如：

  在文件中第10页的示意图中，编号为17的部件相对于编号为18的部件的位置关系是？

  流程：

  1. 路由抽取 page=10。
  2. 检索当前 PDF 内少量文本 chunk，作为补充。
  3. EvidenceBuilder.build_for_page() 读取 MinerU 的第 10 页文本。
  4. 如果页面图片还没渲染，则用 PyMuPDF 从原 PDF 渲染第 10 页。
  5. 图片路径类似：

     work/pages/train/CN114347086A.pdf/page_0010.jpg

  6. 构造视觉 prompt，文本上下文包含两类：

     [上下文1]
     目标页文本：
     ...MinerU 解析出的目标页文本...

     [上下文2]
     补充检索文本：
     ...检索 chunk 1...

     ...检索 chunk 2...

  7. prompt 任务描述变成：

  【任务】根据给定的专利页面图片回答问题。
  【约束】
  1. 只依据给定图片中的可见信息回答，不要臆测。
  2. 仅输出最终答案，不要输出分析过程。
  3. 答案尽量简短、准确。
  ...

  8. 调 vLLM 时消息 content 是多模态格式：

  [
    {"type": "text", "text": prompt},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
  ]

  9. 图片是 base64 data URL，整页传入，不是裁剪区域。

  视觉 prompt 里的“补充检索文本”只是辅助。真正的视觉信息来自整页图。

  模型调用

  vLLM 客户端在 src/ccks_rag/vllm_client.py。

  配置：

  vllm:
    base_url: http://127.0.0.1:8000/v1
    api_key: EMPTY
    model: ccks-qwen-vl
    system_prompt: 你是工业专利图文问答助手。
    timeout: 120
    max_retries: 1
    temperature: 0
    max_tokens: 128
    limit_images_per_prompt: 1

  实际请求：

  POST http://127.0.0.1:8000/v1/chat/completions

  payload 包含：

  {
    "model": "ccks-qwen-vl",
    "messages": [...],
    "temperature": 0,
    "max_tokens": 128
  }

  system_prompt 会作为 system message 加进去。

  一个细节：limit_images_per_prompt: 1 配置存在，但客户端代码没有读取这个字段；真正限制图片数量的是视觉 QA 当前只传一张整页图，以及 README 里 vLLM 启动参数 --limit-mm-per-prompt
  '{"image":1}'。

  答案重试与清洗

  答案清洗在 src/ccks_rag/postprocess.py。

  模型最多请求次数是：

  vllm.max_retries + 1

  默认 max_retries=1，也就是最多两次。

  如果答案满足下面情况，会重试：

  - 空答案
  - 包含“无法确定 / 不能确定 / 未提及 / 不知道”
  - 清洗后超过 generation.retry_on_too_long_chars，默认 80 字
  - 对 page_spatial、page_component，如果答案里有“因为 / 所以 / 可以看出 / 根据”这类解释性词

  清洗规则：

  - 去掉“答案是：”“答：”“根据图中可知”等前缀
  - 去掉“如图所示”“见图1”“参考图1”等引用短语
  - 对所有主要 route 保留第一句
  - 去掉首尾标点

  所以项目倾向输出短答案，不要解释过程。这和评测指标的 Exact Match、ROUGE-1、BERTScore 都比较一致。

  trace 记录了什么

  每条推理除了 prediction，还会写 trace。

  文本题 trace 里有：

  {
    "id": ...,
    "split": ...,
    "document": ...,
    "question": ...,
    "route": "text_qa",
    "raw_answer": ...,
    "final_answer": ...,
    "retry_count": ...,
    "retrieved_chunk_ids": [...],
    "reranked_chunk_ids": [...],
    "prompt_preview": ...,
    "vllm_latency_ms": ...
  }

  视觉题 trace 里有：

  {
    "route": "page_component" | "page_spatial" | ...,
    "retrieved_chunk_ids": [...],
    "retrieval_top_k": ...,
    "page": ...,
    "image_path": ...,
    "prompt_preview": ...,
    ...
  }

  这对排查“检索到了什么、页码对不对、模型看了哪张图”很有用。

  训练/验证划分

  划分逻辑在 src/ccks_rag/splitting.py。

  它按 document 划分，而不是按问题行划分。原因是同一个 PDF 可能有多条问题，如果按问题随机划分，会出现同一 PDF 同时在 train 和 val 中，验证泄漏风险很高。

  默认：

  splits:
    strategy: document
    train_ratio: 0.8
    val_ratio: 0.2

  随机种子：

  project:
    seed: 20260527

  评测与提交

  评测在 src/ccks_rag/evaluation.py 和 scripts/eval_predictions.py。

  指标权重：

  final_score = 0.5 * bert_f1 + 0.25 * rouge1_f1 + 0.25 * em

  配置：

  evaluation:
    em_normalize: true
    rouge_tokenizer: jieba
    bertscore_model: bert-base-chinese

  提交文件每行只保留：

  {"id": 1, "answer": "答案文本"}

  当前实现的关键特点

  这个项目的核心策略可以概括为：

  文档已知，所以不做跨文档召回；
  先把 PDF OCR/解析成文本；
  文本检索负责找同一 PDF 内相关页/块；
  带页码问题直接渲染目标页整图；
  视觉模型同时看整页图、目标页 OCR 文本和少量补充文本；
  文本题用 dense/BM25 + reranker；
  最终统一清洗成短答案。

  它不是典型的“所有文档放一个向量库，先找 document 再找 chunk”的 RAG。因为每条问题自带 document，所以检索范围从一开始就被限定在目标 PDF 内。

  我认为需要特别注意的实现差异

  有几个地方配置和实现不完全一致：

  1. retrieval.backend 默认是 dense

     README 示例常用 --retrieval-mode hybrid。如果不传这个参数，也不改配置，就只跑 dense，不会用 BM25。

  2. text_qa_top_k、page_visual_top_k、page_component_top_k 当前没有被代码读取

     实际 top-k 是 src/ccks_rag/router.py 里硬编码的 5/1/3/1/2。

  3. embedding.batch_size 当前没有传给 SentenceTransformer.encode()
  4. reranker.batch_size 当前没有传给 CrossEncoder.predict()
  5. dense_backend: milvus_lite 只是接口语义和路径命名，当前不是 pymilvus collection，而是本地 JSONL 向量 store。
  6. 图片没有 embedding，也没有图片检索

     多模态只发生在生成阶段，靠显式页码定位整页图。

  一句话总结

  这是一个“文本索引 + 规则路由 + 页码驱动视觉问答”的工业 PDF RAG 系统。检索层只检索 MinerU 解析出的文本 chunk；top-k 主要由路由硬编码控制，hybrid 模式先 dense 20 和 BM25 20 合并再截断；文本题
  会 rerank 后把 top 5 文本塞给模型，视觉题会把目标页整图、目标页 OCR 文本、少量补充检索文本一起塞给 Qwen-VL。w