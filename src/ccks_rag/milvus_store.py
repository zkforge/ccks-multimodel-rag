"""dense 向量检索存储适配层。

当前实现为本地 JSONL 持久化的轻量向量库，接口按 Milvus Lite 检索语义设计，
用于按 split 与 document 过滤后计算相似度并返回候选 chunk。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ccks_rag.chunking import Chunk
from ccks_rag.embeddings import EmbeddingModel, cosine_similarity
from ccks_rag.jsonl import read_jsonl, write_jsonl


class DenseVectorStore:
    """轻量持久化 dense store。

    接口按 Milvus Lite 的文档内检索语义设计：写入时按 `chunk_id` upsert，
    查询时强制按 `split + document` 过滤。后续替换成 pymilvus 时不影响上层合同。
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def upsert(self, chunks: list[Chunk], embedding_model: EmbeddingModel) -> None:
        existing = self._read()
        replaced_keys = {(chunk.split, chunk.document) for chunk in chunks}
        kept = [
            row
            for row in existing
            if (str(row["split"]), str(row["document"])) not in replaced_keys
            and row.get("chunk_id") not in {chunk.chunk_id for chunk in chunks}
        ]
        vectors = embedding_model.embed_texts(chunk.text for chunk in chunks)
        records = []
        for chunk, vector in zip(chunks, vectors):
            record = chunk.asdict()
            record["vector"] = vector
            records.append(record)
        write_jsonl(self.path, kept + records)

    def search(
        self,
        query: str,
        split: str,
        document: str,
        top_k: int,
        embedding_model: EmbeddingModel,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        query_vector = embedding_model.embed_texts([query])[0]
        candidates = [
            row
            for row in self._read()
            if str(row.get("split")) == split and str(row.get("document")) == document
        ]
        scored = []
        for row in candidates:
            score = cosine_similarity(query_vector, [float(value) for value in row["vector"]])
            scored.append({key: value for key, value in row.items() if key != "vector"} | {"score": score})
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]

    def _read(self) -> list[dict[str, Any]]:
        return read_jsonl(self.path) if self.path.exists() else []


class DenseRetriever:
    def __init__(self, store: DenseVectorStore, embedding_model: EmbeddingModel) -> None:
        self.store = store
        self.embedding_model = embedding_model

    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        return self.store.search(question, split=split, document=document, top_k=top_k, embedding_model=self.embedding_model)
