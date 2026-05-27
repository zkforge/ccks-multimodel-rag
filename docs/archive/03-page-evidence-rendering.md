# Issue 03: 页面证据、页码校验与整页图缓存

## 依赖

- Issue 00
- Issue 02

## 输入产物

- MinerU 离线输出目录。
- PDF 文档。
- 问题 JSONL。

## 输出产物

- `work/pages/<split>/<document>/page_0007.jpg`
- page evidence 对象：目标页整图、页内文本、page、document。
- `work/logs/parse_errors.jsonl`

## 目标

把指定问题转换成可供 VLM 使用的页面证据包，并硬性验证 1-based 业务页码不会发生 off-by-one。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_page_evidence.py::test_extract_page_number_uses_one_based_page_no`
  - 输入包含“第7页”的问题，断言业务页码为 `7`。
- `tests/test_page_evidence.py::test_render_second_page_from_synthetic_pdf_is_really_second_page`
  - 构造 3 页 synthetic PDF，每页写入明显页号。
  - 渲染第 2 页后，用 PyMuPDF 文本或图像标记校验确实来自第 2 页。
- `tests/test_page_evidence.py::test_mineru_page_index_normalizes_zero_based_and_one_based`
  - synthetic MinerU 输出同时覆盖 0-based 和 1-based page 字段。
  - 断言统一成业务 1-based 页码。
- `tests/test_page_evidence.py::test_build_page_evidence_includes_image_and_page_text`
  - 断言证据包包含 `image_path`、`page_text`、`page`。
- `tests/test_page_evidence.py::test_missing_mineru_or_page_is_logged`
  - 缺失解析目录或不存在页码时写入日志。

先运行：

```bash
pytest tests/test_page_evidence.py -q
```

预期：测试失败。

## 实现范围

- 实现 `mineru_reader.py`。
- 实现 `render_pages.py`。
- 实现 `EvidenceBuilder`。
- 文件命名使用 1-based 页码：`page_0007.jpg`。

## 验收

```bash
pytest tests/test_page_evidence.py -q
python scripts/prepare_data.py --config configs/default.yaml --split train --limit-docs 5
```

## 不做事项

- 不输入局部图块。
- 不做 OCR 兜底。
- 不接 Milvus。
- 不调用 vLLM。
