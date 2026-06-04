"""BM25 稀疏检索与 dense/sparse 混合检索实现。

负责把 chunk 文本分词后持久化为本地索引，并按 split 与 document 约束检索范围。
BM25 排序直接使用 rank-bm25 的 BM25Okapi，HybridRetriever 在 dense 检索结果
和 BM25 结果之间做去重合并，供流水线统一调用。
"""

from __future__ import annotations

import math
import pickle
import re
from pathlib import Path
from typing import Any, Iterable

from ccks_rag.chunking import Chunk


class BM25Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def upsert(self, chunks: list[Chunk]) -> None:
        records = self._read()
        replaced_keys = {(chunk.split, chunk.document) for chunk in chunks}
        kept = [
            record
            for record in records
            if (str(record["split"]), str(record["document"])) not in replaced_keys
            and record.get("chunk_id") not in {chunk.chunk_id for chunk in chunks}
        ]
        new_records = []
        for chunk in chunks:
            row = chunk.asdict()
            row["tokens"] = tokenize_chinese(chunk.text)
            new_records.append(row)
        self._write(kept + new_records)

    def search(self, query: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        query_tokens = tokenize_chinese(query)
        candidates = [
            record
            for record in self._read()
            if str(record.get("split")) == split and str(record.get("document")) == document
        ]
        scores = bm25_scores(query_tokens, [record["tokens"] for record in candidates])
        results = []
        for record, score in zip(candidates, scores):
            row = {key: value for key, value in record.items() if key != "tokens"}
            row["score"] = score
            results.append(row)
        return sorted(results, key=lambda item: item["score"], reverse=True)[:top_k]

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as file:
            return pickle.load(file)

    def _write(self, records: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as file:
            pickle.dump(records, file)


class HybridRetriever:
    def __init__(self, dense_retriever: Any, sparse_store: BM25Store, dense_top_k: int = 20, sparse_top_k: int = 20) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_store = sparse_store
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k

    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        dense_results = self.dense_retriever.retrieve(question, split, document, self.dense_top_k)
        sparse_results = self.sparse_store.search(question, split, document, self.sparse_top_k)
        merged = merge_hybrid_results(dense_results, sparse_results)
        return merged[:top_k]


def merge_hybrid_results(dense_results: list[dict[str, Any]], sparse_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for source, results in (("dense", dense_results), ("sparse", sparse_results)):
        for result in results:
            chunk_id = str(result["chunk_id"])
            row = merged.setdefault(
                chunk_id,
                {key: value for key, value in result.items() if key != "score"} | {"source_scores": {}, "sources": []},
            )
            score = float(result.get("score", 0.0))
            row["source_scores"][source] = score
            if source not in row["sources"]:
                row["sources"].append(source)
    for row in merged.values():
        row["score"] = sum(float(value) for value in row["source_scores"].values())
    return sorted(merged.values(), key=lambda item: item["score"], reverse=True)


def tokenize_chinese(text: str) -> list[str]:
    try:
        import jieba

        return [token for token in jieba.cut(text) if token.strip()]
    except ModuleNotFoundError:
        return _fallback_tokenize(text)


def _fallback_tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for part in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower()):
        tokens.append(part)
    return tokens


def bm25_scores(query_tokens: list[str], documents: list[list[str]]) -> list[float]:
    """Return BM25Okapi scores from rank-bm25 for the provided tokenized corpus."""
    if not documents:
        return []
    try:
        from rank_bm25 import BM25Okapi
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure is environment-specific.
        raise ModuleNotFoundError("缺少 rank-bm25 依赖，请先运行 `uv sync --extra dev` 或安装项目依赖。") from exc
    scores = BM25Okapi(documents).get_scores(query_tokens)
    return [float(score) for score in scores]


def _bm25_scores(query_tokens: list[str], documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Legacy local BM25 implementation retained only as a formula reference."""
    if not documents:
        return []
    avgdl = sum(len(document) for document in documents) / len(documents)
    doc_freq = _document_frequency(documents)
    scores = []
    for document in documents:
        score = 0.0
        frequencies = _term_frequency(document)
        doc_len = len(document) or 1
        for token in query_tokens:
            freq = frequencies.get(token, 0)
            if freq == 0:
                continue
            idf = math.log(1 + (len(documents) - doc_freq.get(token, 0) + 0.5) / (doc_freq.get(token, 0) + 0.5))
            denominator = freq + k1 * (1 - b + b * doc_len / (avgdl or 1))
            score += idf * (freq * (k1 + 1)) / denominator
        scores.append(score)
    return scores


def _document_frequency(documents: Iterable[list[str]]) -> dict[str, int]:
    frequency: dict[str, int] = {}
    for document in documents:
        for token in set(document):
            frequency[token] = frequency.get(token, 0) + 1
    return frequency


def _term_frequency(tokens: list[str]) -> dict[str, int]:
    frequency: dict[str, int] = {}
    for token in tokens:
        frequency[token] = frequency.get(token, 0) + 1
    return frequency
