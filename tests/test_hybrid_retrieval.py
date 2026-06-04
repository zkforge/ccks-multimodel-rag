"""验证 BM25 稀疏检索和 hybrid 检索结果融合。"""

from __future__ import annotations

import sys
import types
from pathlib import Path

from rank_bm25 import BM25Okapi

from ccks_rag.bm25_store import BM25Store, HybridRetriever, bm25_scores, tokenize_chinese
from ccks_rag.chunking import Chunk


def test_bm25_index_filters_by_split_and_document(tmp_path: Path) -> None:
    store = BM25Store(tmp_path / "bm25.pkl")
    store.upsert(
        [
            _chunk("train", "doc-a.pdf", "液压泵 目标文本"),
            _chunk("train", "doc-b.pdf", "液压泵 其他文档"),
            _chunk("test", "doc-a.pdf", "液压泵 其他 split"),
        ]
    )

    results = store.search("液压泵", split="train", document="doc-a.pdf", top_k=10)

    assert results
    assert {row["split"] for row in results} == {"train"}
    assert {row["document"] for row in results} == {"doc-a.pdf"}


def test_hybrid_merges_dense_and_sparse_without_duplicate_chunk_ids(tmp_path: Path) -> None:
    sparse = BM25Store(tmp_path / "bm25.pkl")
    sparse.upsert([_chunk("train", "doc-a.pdf", "液压泵 target"), _chunk("train", "doc-a.pdf", "阀门 text", index=1)])
    dense = _DenseStub(
        [
            {"chunk_id": "train:doc-a.pdf:p0001:block_text:0000", "split": "train", "document": "doc-a.pdf", "text": "dense", "score": 0.9},
            {"chunk_id": "train:doc-a.pdf:p0001:block_text:9999", "split": "train", "document": "doc-a.pdf", "text": "dense only", "score": 0.8},
        ]
    )
    retriever = HybridRetriever(dense, sparse, dense_top_k=5, sparse_top_k=5)

    results = retriever.retrieve("液压泵", "train", "doc-a.pdf", top_k=10)

    chunk_ids = [row["chunk_id"] for row in results]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_hybrid_keeps_source_scores_for_trace(tmp_path: Path) -> None:
    sparse = BM25Store(tmp_path / "bm25.pkl")
    sparse.upsert([_chunk("train", "doc-a.pdf", "液压泵 target")])
    dense = _DenseStub(
        [{"chunk_id": "train:doc-a.pdf:p0001:block_text:0000", "split": "train", "document": "doc-a.pdf", "text": "dense", "score": 0.9}]
    )

    result = HybridRetriever(dense, sparse).retrieve("液压泵", "train", "doc-a.pdf", top_k=1)[0]

    assert "dense" in result["source_scores"]
    assert "sparse" in result["source_scores"]
    assert {"dense", "sparse"} <= set(result["sources"])


def test_chinese_tokenization_uses_jieba(monkeypatch) -> None:
    calls = []
    jieba_module = types.SimpleNamespace(cut=lambda text: calls.append(text) or ["液压泵", "阀门"])
    monkeypatch.setitem(sys.modules, "jieba", jieba_module)

    tokens = tokenize_chinese("液压泵阀门")

    assert calls == ["液压泵阀门"]
    assert tokens == ["液压泵", "阀门"]


def test_rebuild_same_document_is_idempotent(tmp_path: Path) -> None:
    store = BM25Store(tmp_path / "bm25.pkl")
    chunks = [_chunk("train", "doc-a.pdf", "液压泵 target")]

    store.upsert(chunks)
    store.upsert(chunks)

    assert len(store.search("液压泵", "train", "doc-a.pdf", 10)) == 1


def test_train_and_test_sparse_indexes_coexist(tmp_path: Path) -> None:
    store = BM25Store(tmp_path / "bm25.pkl")
    store.upsert([_chunk("train", "doc-a.pdf", "训练 液压泵")])
    store.upsert([_chunk("test", "doc-a.pdf", "测试 液压泵")])

    assert store.search("训练", "train", "doc-a.pdf", 10)
    assert store.search("测试", "test", "doc-a.pdf", 10)


def test_bm25_scores_match_rank_bm25_package() -> None:
    documents = [["液压泵", "target"], ["阀门", "text"]]
    query = ["液压泵"]

    actual = bm25_scores(query, documents)
    expected = [float(score) for score in BM25Okapi(documents).get_scores(query)]

    assert actual == expected


class _DenseStub:
    def __init__(self, results: list[dict[str, object]]) -> None:
        self.results = results

    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, object]]:
        return self.results[:top_k]


def _chunk(split: str, document: str, text: str, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{split}:{document}:p0001:block_text:{index:04d}",
        split=split,
        document=document,
        page=1,
        chunk_type="block_text",
        text=text,
    )

