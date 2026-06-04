"""Milvus dense 向量检索存储适配层。

使用 pymilvus 的 MilvusClient 写入和查询本地 Milvus Lite collection，并在查询时
强制按 split 与 document 过滤，保证每个问题只在当前 PDF 内召回 chunk。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ccks_rag.chunking import Chunk
from ccks_rag.embeddings import EmbeddingModel


class DenseVectorStore:
    """Milvus dense store.

    `path` 是 Milvus Lite 数据库路径；`collection_name` 是保存 chunk 向量的 collection。
    写入时按 `split + document` 删除旧记录再插入新 chunk，避免重建文档后保留陈旧 chunk。
    """

    def __init__(
        self,
        path: str | Path,
        collection_name: str = "ccks_chunks",
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.collection_name = collection_name
        self.client_factory = client_factory

    def upsert(self, chunks: list[Chunk], embedding_model: EmbeddingModel) -> None:
        if not chunks:
            return
        vectors = embedding_model.embed_texts(chunk.text for chunk in chunks)
        if not vectors:
            return
        client = self._client()
        self._ensure_collection(client, dimension=len(vectors[0]))
        load_collection_if_available(client, self.collection_name)
        for split, document in sorted({(chunk.split, chunk.document) for chunk in chunks}):
            client.delete(collection_name=self.collection_name, filter=metadata_filter(split, document))
        records = []
        for chunk, vector in zip(chunks, vectors):
            records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "split": chunk.split,
                    "document": chunk.document,
                    "page": int(chunk.page),
                    "chunk_type": chunk.chunk_type,
                    "text": chunk.text,
                    "block_id": chunk.block_id or "",
                    "vector": [float(value) for value in vector],
                }
            )
        client.insert(collection_name=self.collection_name, data=records)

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
        client = self._client()
        if not client.has_collection(self.collection_name):
            return []
        load_collection_if_available(client, self.collection_name)
        rows = client.search(
            collection_name=self.collection_name,
            data=[[float(value) for value in query_vector]],
            filter=metadata_filter(split, document),
            limit=top_k,
            output_fields=["chunk_id", "split", "document", "page", "chunk_type", "text", "block_id"],
        )
        return [milvus_hit_to_row(hit) for hit in (rows[0] if rows else [])]

    def _client(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        factory = self.client_factory or get_milvus_client
        return factory(uri=str(self.path))

    def _ensure_collection(self, client: Any, dimension: int) -> None:
        if client.has_collection(self.collection_name):
            return
        data_type = get_data_type()
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="chunk_id", datatype=data_type.VARCHAR, is_primary=True, max_length=512)
        schema.add_field(field_name="split", datatype=data_type.VARCHAR, max_length=32)
        schema.add_field(field_name="document", datatype=data_type.VARCHAR, max_length=512)
        schema.add_field(field_name="page", datatype=data_type.INT64)
        schema.add_field(field_name="chunk_type", datatype=data_type.VARCHAR, max_length=64)
        schema.add_field(field_name="text", datatype=data_type.VARCHAR, max_length=65535)
        schema.add_field(field_name="block_id", datatype=data_type.VARCHAR, max_length=512)
        schema.add_field(field_name="vector", datatype=data_type.FLOAT_VECTOR, dim=dimension)
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level="Strong",
        )


def get_milvus_client(**kwargs: Any) -> Any:
    try:
        from pymilvus import MilvusClient
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure is environment-specific.
        raise ModuleNotFoundError("缺少 pymilvus 依赖，请先运行 `uv sync --extra dev` 或安装项目依赖。") from exc
    return MilvusClient(**kwargs)


def get_data_type() -> Any:
    try:
        from pymilvus import DataType
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure is environment-specific.
        raise ModuleNotFoundError("缺少 pymilvus 依赖，请先运行 `uv sync --extra dev` 或安装项目依赖。") from exc
    return DataType


def load_collection_if_available(client: Any, collection_name: str) -> None:
    load = getattr(client, "load_collection", None)
    if callable(load):
        load(collection_name=collection_name)


def metadata_filter(split: str, document: str) -> str:
    return f'split == "{escape_milvus_string(split)}" and document == "{escape_milvus_string(document)}"'


def escape_milvus_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def milvus_hit_to_row(hit: Any) -> dict[str, Any]:
    entity = hit.get("entity", {}) if isinstance(hit, dict) else getattr(hit, "entity", {})
    distance = hit.get("distance", hit.get("score", 0.0)) if isinstance(hit, dict) else getattr(hit, "distance", 0.0)
    row = dict(entity)
    row["score"] = float(distance)
    if row.get("block_id") == "":
        row["block_id"] = None
    return row


class DenseRetriever:
    def __init__(self, store: DenseVectorStore, embedding_model: EmbeddingModel) -> None:
        self.store = store
        self.embedding_model = embedding_model

    def retrieve(self, question: str, split: str, document: str, top_k: int) -> list[dict[str, Any]]:
        return self.store.search(question, split=split, document=document, top_k=top_k, embedding_model=self.embedding_model)
