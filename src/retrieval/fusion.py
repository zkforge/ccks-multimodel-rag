"""
检索融合工具。

提供文档内 BM25 词法排序和 RRF 融合。这里保持为纯函数，避免和具体
Milvus 存储实现耦合，便于单元测试和后续替换为服务端 sparse 检索。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TypeVar

import jieba

T = TypeVar("T")

TOKEN_PATTERN = re.compile(r"[0-9a-zA-Z_\u4e00-\u9fff]")


def tokenize_for_bm25(text: str) -> list[str]:
    """面向中文技术文档的轻量 BM25 分词。

    Args:
        text: 原始查询或 chunk 文本。

    Returns:
        小写化后的 token 列表，过滤纯标点和空白。
    """
    tokens: list[str] = []
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if token and TOKEN_PATTERN.search(token):
            tokens.append(token)
    return tokens


def bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """计算查询与多篇文档的 BM25 分数。

    Args:
        query: 用户查询。
        documents: 候选文档文本，与返回分数一一对应。
        k1: 词频饱和参数，常用 1.2 到 2.0。
        b: 文档长度归一化参数，常用 0.75。

    Returns:
        与 ``documents`` 等长的 BM25 分数列表。
    """
    if not documents:
        return []

    tokenized_docs = [tokenize_for_bm25(document) for document in documents]
    doc_lengths = [len(tokens) for tokens in tokenized_docs]
    avg_doc_length = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0
    if avg_doc_length == 0:
        return [0.0 for _ in documents]

    doc_freq: Counter[str] = Counter()
    for tokens in tokenized_docs:
        doc_freq.update(set(tokens))

    query_terms = tokenize_for_bm25(query)
    if not query_terms:
        return [0.0 for _ in documents]

    doc_count = len(documents)
    scores: list[float] = []
    for tokens, doc_length in zip(tokenized_docs, doc_lengths):
        term_freq = Counter(tokens)
        score = 0.0
        for term in query_terms:
            tf = term_freq.get(term, 0)
            if tf == 0:
                continue

            # Okapi BM25 IDF，+1 避免高频词出现负贡献。
            idf = math.log(1 + (doc_count - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            denominator = tf + k1 * (1 - b + b * doc_length / avg_doc_length)
            score += idf * tf * (k1 + 1) / denominator
        scores.append(score)

    return scores


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    *,
    key: Callable[[T], str],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[tuple[T, float]]:
    """用 Reciprocal Rank Fusion 合并多个排序结果。

    Args:
        rankings: 多路排序列表，列表内部按相关性从高到低排列。
        key: 提取唯一 ID 的函数，用于跨排序列表去重。
        rrf_k: RRF 平滑参数，常用 60。
        top_k: 最多返回数量，None 表示返回全部。

    Returns:
        ``(item, fused_score)`` 列表，按融合分数降序排列。
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k 必须为正整数")

    items: dict[str, T] = {}
    scores: dict[str, float] = {}
    first_seen_order: dict[str, int] = {}
    order = 0

    for ranking in rankings:
        seen_in_ranking: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            item_key = key(item)
            if item_key in seen_in_ranking:
                continue
            seen_in_ranking.add(item_key)

            if item_key not in items:
                items[item_key] = item
                first_seen_order[item_key] = order
                order += 1

            scores[item_key] = scores.get(item_key, 0.0) + 1.0 / (rrf_k + rank)

    fused = [(items[item_key], score) for item_key, score in scores.items()]
    fused.sort(
        key=lambda pair: (-pair[1], first_seen_order[key(pair[0])]),
    )
    return fused[:top_k] if top_k is not None else fused
