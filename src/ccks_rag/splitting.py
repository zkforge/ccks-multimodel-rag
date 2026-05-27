"""文档级训练/验证划分工具。

按 document 而不是问题行划分数据，避免同一 PDF 的问题同时出现在训练和验证集合中。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any


def create_document_split(rows: list[dict[str, Any]], train_ratio: float = 0.8, seed: int = 20260527) -> tuple[list[str], list[str]]:
    documents = sorted({str(row["document"]) for row in rows})
    rng = random.Random(seed)
    rng.shuffle(documents)
    if not documents:
        return [], []
    train_count = int(round(len(documents) * train_ratio))
    train_count = min(max(train_count, 1), len(documents))
    if len(documents) > 1 and train_count == len(documents):
        train_count -= 1
    train_docs = sorted(documents[:train_count])
    val_docs = sorted(documents[train_count:])
    return train_docs, val_docs


def write_document_split(output_dir: str | Path, train_docs: list[str], val_docs: list[str]) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    train_path = directory / "train_docs.txt"
    val_path = directory / "val_docs.txt"
    train_path.write_text("\n".join(train_docs) + ("\n" if train_docs else ""), encoding="utf-8")
    val_path.write_text("\n".join(val_docs) + ("\n" if val_docs else ""), encoding="utf-8")
    return {"train_docs": train_path, "val_docs": val_path}
