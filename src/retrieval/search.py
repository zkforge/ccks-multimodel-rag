"""
端到端检索接口。

将 Embedder 和 MilvusStore 组合为统一的检索接口，支持按 chunk 类型
和章节过滤。

使用示例::

    embedder = Embedder()
    store = MilvusStore()
    retriever = Retriever(embedder, store)
    results = retriever.search("连铸导辊如何冷却？", top_k=10, chunk_types=["text", "table"], doc_id="CN102414247A")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from src.retrieval.milvus_client import MilvusStore
from src.embedding.embedder import Embedder, table_html_to_text
from src.retrieval.fusion import bm25_scores, reciprocal_rank_fusion

logger = logging.getLogger(__name__)

DOC_QUERY_LIMIT = 10000


@dataclass
class SearchResult:
    """单条检索结果。"""
    chunk_id: str
    doc_id: str
    chunk_type: str
    section: str
    content: str
    image_path: str | None
    page_start: int
    page_end: int
    score: float

    def __repr__(self) -> str:
        return (f"SearchResult(chunk_id={self.chunk_id!r}, "
                f"type={self.chunk_type!r}, section={self.section!r}, "
                f"score={self.score:.4f})")


class Retriever:
    """端到端检索器。

    Args:
        embedder: Embedding 模型实例。
        store: Milvus 存储实例。
    """

    def __init__(self, embedder: Embedder, store: MilvusStore):
        self._embedder = embedder
        self._store = store

    def search(
        self,
        query: str,
        top_k: int = 10,
        chunk_types: Optional[list[str]] = None,
        sections: Optional[list[str]] = None,
        doc_id: Optional[str] = None,
    ) -> list[SearchResult]:
        """文本查询检索。

        Args:
            query: 查询文本。
            top_k: 返回结果数量。
            chunk_types: 按 chunk 类型过滤，如 ``["text", "table"]``。
            sections: 按章节过滤，如 ``["具体实施方式", "附图说明"]``。
            doc_id: 限定在指定文档内检索，如 ``"CN102414247A"``。

        Returns:
            SearchResult 列表，按相似度降序排列。
        """
        # 1. 查询向量化
        logger.info("检索查询: %s (top_k=%d)", query[:80], top_k)
        query_vec = self._embedder.encode([query], show_progress=False)[0]

        # 2. 构建过滤表达式
        expr = self._build_filter_expr(
            doc_id=doc_id,
            chunk_types=chunk_types,
            sections=sections,
        )
        if expr:
            logger.info("过滤条件: %s", expr)

        if doc_id:
            results = self._search_within_doc(
                query_vec=query_vec,
                expr=expr,
                top_k=top_k,
            )
            logger.info("检索返回 %d 条结果", len(results))
            return results

        # 3. Milvus 全库向量检索
        raw_results = self._store.search(
            query_vector=query_vec,
            top_k=top_k,
            expr=expr,
        )

        # 4. 转换结果
        results: list[SearchResult] = []
        for hits in raw_results:
            for hit in hits:
                results.append(self._to_search_result(hit, score=hit.get("distance", 0.0)))

        logger.info("检索返回 %d 条结果", len(results))
        return results

    def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        chunk_types: Optional[list[str]] = None,
        sections: Optional[list[str]] = None,
        doc_id: Optional[str] = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """限定文档内的 dense + BM25 + RRF 混合检索。

        当前项目默认使用 Milvus Lite，Milvus 服务端 BM25 full-text search 不适用；
        因此这里在指定 ``doc_id`` 后拉取文档候选，在本地分别做 dense cosine
        和 BM25 排序，再用 RRF 融合。
        """
        if not doc_id:
            raise ValueError("hybrid_search 仅支持传入 doc_id 的文档内检索")

        logger.info("混合检索查询: %s (top_k=%d, rrf_k=%d)", query[:80], top_k, rrf_k)
        query_vec = self._embedder.encode([query], show_progress=False)[0]
        expr = self._build_filter_expr(
            doc_id=doc_id,
            chunk_types=chunk_types,
            sections=sections,
        )
        logger.info("过滤条件: %s", expr)

        rows = self._query_doc_rows(expr)
        if not rows:
            return []

        dense_results = self._rank_rows_by_dense(
            query_vec=query_vec,
            rows=rows,
            limit=len(rows),
        )
        bm25_results = self._rank_rows_by_bm25(
            query=query,
            rows=rows,
            limit=len(rows),
        )
        rankings = [dense_results]
        if bm25_results:
            rankings.append(bm25_results)

        fused = reciprocal_rank_fusion(
            rankings,
            key=lambda result: result.chunk_id,
            rrf_k=rrf_k,
            top_k=top_k,
        )
        results = [replace(result, score=score) for result, score in fused]
        logger.info(
            "混合检索返回 %d 条结果（dense=%d, bm25=%d）",
            len(results),
            len(dense_results),
            len(bm25_results),
        )
        return results

    def _search_within_doc(
        self,
        query_vec: list[float] | np.ndarray,
        expr: str,
        top_k: int,
    ) -> list[SearchResult]:
        """指定文档内检索。

        Milvus Lite 当前对小范围 doc_id 过滤的 ANN 检索可能返回空结果，
        因此文档内问答先用标量条件取出候选 chunk，再在本地做 cosine 排序。
        """
        rows = self._query_doc_rows(expr)
        if not rows:
            return []

        return self._rank_rows_by_dense(query_vec=query_vec, rows=rows, limit=top_k)

    def _query_doc_rows(self, expr: str) -> list[dict]:
        """按标量条件取出文档内候选 chunk。"""
        rows = self._store.query(
            expr=expr,
            output_fields=[
                "id",
                "doc_id",
                "chunk_type",
                "section",
                "page_start",
                "page_end",
                "content",
                "image_path",
                "vector",
            ],
            limit=DOC_QUERY_LIMIT,
        )
        return rows

    def _rank_rows_by_dense(
        self,
        query_vec: list[float] | np.ndarray,
        rows: list[dict],
        limit: int,
    ) -> list[SearchResult]:
        """用 dense cosine 对候选 rows 排序。"""
        query_array = np.asarray(query_vec, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_array))

        scored_results: list[SearchResult] = []
        for row in rows:
            vector = np.asarray(row.get("vector", []), dtype=np.float32)
            score = self._cosine_similarity(query_array, query_norm, vector)
            scored_results.append(self._to_search_result(row, score=score))

        scored_results.sort(key=lambda result: result.score, reverse=True)
        return scored_results[:limit]

    def _rank_rows_by_bm25(
        self,
        query: str,
        rows: list[dict],
        limit: int,
    ) -> list[SearchResult]:
        """用本地 BM25 对候选 rows 排序，只保留有词法命中的结果。"""
        documents = [self._content_for_bm25(row) for row in rows]
        scores = bm25_scores(query=query, documents=documents)
        scored_results = [
            self._to_search_result(row, score=score)
            for row, score in zip(rows, scores)
            if score > 0
        ]
        scored_results.sort(key=lambda result: result.score, reverse=True)
        return scored_results[:limit]

    @staticmethod
    def _cosine_similarity(
        query_vec: np.ndarray,
        query_norm: float,
        doc_vec: np.ndarray,
    ) -> float:
        """计算 cosine 相似度，空向量或零向量返回 0。"""
        if doc_vec.size == 0 or query_norm == 0:
            return 0.0

        doc_norm = float(np.linalg.norm(doc_vec))
        if doc_norm == 0:
            return 0.0

        return float(np.dot(query_vec, doc_vec) / (query_norm * doc_norm))

    @staticmethod
    def _to_search_result(hit_or_entity: dict, score: float) -> SearchResult:
        """兼容 Milvus search hit 和 query entity 两种返回结构。"""
        entity = hit_or_entity.get("entity", hit_or_entity)
        return SearchResult(
            chunk_id=entity.get("id", ""),
            doc_id=entity.get("doc_id", ""),
            chunk_type=entity.get("chunk_type", ""),
            section=entity.get("section", ""),
            content=entity.get("content", ""),
            image_path=entity.get("image_path") or None,
            page_start=entity.get("page_start", 0),
            page_end=entity.get("page_end", 0),
            score=score,
        )

    @staticmethod
    def _content_for_bm25(row: dict) -> str:
        """提取用于 BM25 的文本，表格 HTML 转成可匹配的 TSV 文本。"""
        content = row.get("content", "") or ""
        if row.get("chunk_type") == "table" and content.lstrip().startswith("<table"):
            return table_html_to_text(content)
        return content

    @staticmethod
    def _build_filter_expr(
        doc_id: Optional[str],
        chunk_types: Optional[list[str]],
        sections: Optional[list[str]],
    ) -> str | None:
        """构建 Milvus 标量过滤表达式。"""
        filters: list[str] = []
        if doc_id:
            filters.append(f"doc_id == '{doc_id}'")
        if chunk_types:
            type_conds = [f"chunk_type == '{t}'" for t in chunk_types]
            filters.append("(" + " or ".join(type_conds) + ")")
        if sections:
            sec_conds = [f"section == '{s}'" for s in sections]
            filters.append("(" + " or ".join(sec_conds) + ")")

        return " and ".join(filters) if filters else None

    def format_results(self, results: list[SearchResult], max_content_len: int = 200) -> str:
        """将检索结果格式化为可读字符串。

        Args:
            results: 检索结果列表。
            max_content_len: 每条结果内容的最大显示长度。

        Returns:
            格式化的多行字符串。
        """
        lines: list[str] = []
        for i, r in enumerate(results):
            content = r.content[:max_content_len].replace("\n", " ")
            lines.append(
                f"[{i+1}] {r.score:.4f} | {r.chunk_type:<5} | {r.section:<12} | "
                f"chunk={r.chunk_id} | {content}..."
            )
            if r.image_path:
                lines[-1] += f"  [image: {r.image_path}]"
        return "\n".join(lines)
