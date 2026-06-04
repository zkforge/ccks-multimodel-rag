#!/usr/bin/env python
"""Download Qwen3 embedding and reranker models."""

from __future__ import annotations


def main() -> int:
    try:
        from modelscope import snapshot_download
    except ModuleNotFoundError as exc:
        raise SystemExit("缺少 modelscope，请先运行: python -m pip install -U modelscope") from exc

    snapshot_download(
        "Qwen/Qwen3-Embedding-0.6B",
        local_dir="models/embedding/Qwen3-Embedding-0.6B",
        ignore_patterns=["onnx/*", "imgs/*", "*.jpg", "*.jpeg", "*.png", "*.webp"],
        max_workers=2,
    )
    snapshot_download(
        "Qwen/Qwen3-Reranker-0.6B",
        local_dir="models/reranker/Qwen3-Reranker-0.6B",
        ignore_patterns=["onnx/*", "imgs/*", "*.jpg", "*.jpeg", "*.png", "*.webp"],
        max_workers=2,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
