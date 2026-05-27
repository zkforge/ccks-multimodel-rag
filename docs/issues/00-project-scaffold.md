# Issue 00: 项目脚手架、依赖与基础测试合同

## 依赖

无。

## 输入产物

- `README.md`
- `PLANS.md`
- `configs/default.yaml`

## 输出产物

- `pyproject.toml` 或等价依赖文件。
- `src/ccks_rag/` 基础包。
- `tests/` 基础测试目录。
- 可运行的 `pytest` 命令。

## 目标

建立最小可安装、可测试的 Python 项目骨架。后续 issue 不再各自决定依赖、包路径、入口安装方式和测试约定。

## 测试先行

先写以下测试，确认失败后再实现：

- `tests/test_project_scaffold.py::test_package_importable`
  - `import ccks_rag` 应成功。
- `tests/test_project_scaffold.py::test_default_config_loads`
  - 能加载 `configs/default.yaml`。
  - 默认配置不得包含 `data/test/answers.jsonl` 路径。
- `tests/test_project_scaffold.py::test_jsonl_roundtrip_preserves_numeric_id`
  - JSONL 读写后 `id` 仍为 `int`。

先运行：

```bash
pytest tests/test_project_scaffold.py -q
```

预期：测试失败。

## 实现范围

- 创建 `pyproject.toml`，声明最小依赖范围：
  - 基础：`pyyaml`、`pytest`、`tqdm`。
  - PDF/图像：`pymupdf`、`pillow`。
  - 检索：`pymilvus`、`sentence-transformers`、`rank-bm25`、`jieba`。
  - 评估：`bert-score`、`torch`、`transformers`。
  - HTTP：`httpx` 或 `requests`。
- 创建 `src/ccks_rag/__init__.py`。
- 创建 `src/ccks_rag/__main__.py`，提供最小 `--help` 入口。
- 实现基础配置加载和 JSONL IO。

## 验收

```bash
pytest tests/test_project_scaffold.py -q
python -m ccks_rag --help
```

## 不做事项

- 不实现推理 pipeline。
- 不接 MinerU、Milvus、vLLM。
- 不下载模型权重。
