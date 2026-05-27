# Issue 02: MinerU CLI 批处理与输出校验

## 依赖

- Issue 00

## 输入产物

- `data/train/documents/*.pdf`
- `data/test/documents/*.pdf`
- 本地已安装的 MinerU CLI。

## 输出产物

- `work/mineru/train/<document>/...`
- `work/mineru/test/<document>/...`
- `work/logs/mineru_parse_errors.jsonl`

## 目标

补齐真实链路的前置产物：对 PDF 批量调用 MinerU CLI，校验输出目录，支持失败重跑。主 pipeline 后续只读取这些离线结果。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_mineru_batch.py::test_build_mineru_command_contains_input_output_and_split`
  - 不真正调用 MinerU，只校验命令构造。
- `tests/test_mineru_batch.py::test_skip_existing_valid_output`
  - 已存在 `content_list.json` 或 `middle.json` 时默认跳过。
- `tests/test_mineru_batch.py::test_failed_parse_is_logged`
  - fake subprocess 返回非 0，断言写入错误日志。
- `tests/test_mineru_batch.py::test_retry_failed_documents_only`
  - 给定错误日志，只重跑失败文档。

先运行：

```bash
pytest tests/test_mineru_batch.py -q
```

预期：测试失败。

## 实现范围

- 实现 `scripts/run_mineru.py`。
- 支持 `--split train|test`、`--limit-docs`、`--retry-failed`、`--force`。
- 校验每个输出目录至少包含可读的 `content_list.json`、`middle.json` 或 `markdown.md`。
- 失败写入结构化 JSONL 日志。

## 验收

```bash
pytest tests/test_mineru_batch.py -q
python scripts/run_mineru.py --config configs/default.yaml --split train --limit-docs 5
```

## 不做事项

- 不解析 MinerU JSON 内容。
- 不渲染页图。
- 不接 vLLM 或 Milvus。
