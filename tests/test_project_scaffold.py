"""验证项目基础结构、默认配置和 JSONL 工具行为。"""

from __future__ import annotations

from pathlib import Path

import ccks_rag
from ccks_rag.config import load_config
from ccks_rag.jsonl import read_jsonl, write_jsonl


def test_package_importable() -> None:
    assert ccks_rag.__version__


def test_default_config_loads() -> None:
    config = load_config("configs/default.yaml")
    rendered = str(config)

    assert config["project"]["work_dir"] == "work"
    assert "data/test/answers.jsonl" not in rendered


def test_jsonl_roundtrip_preserves_numeric_id(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"

    write_jsonl(path, [{"id": 1, "answer": "答案"}])

    assert isinstance(read_jsonl(path)[0]["id"], int)
