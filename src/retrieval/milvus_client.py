"""
Milvus 向量存储与检索模块。

管理 Milvus Collection 的生命周期：创建、插入、索引构建、查询。
默认使用 Milvus Lite，本地文件持久化，无需 Docker Standalone 服务。

使用示例::

    store = MilvusStore()
    store.create_collection(drop_existing=True)
    store.insert(data)   # data = [{id, doc_id, ..., vector}]
    store.build_index()
    results = store.search(query_vector, top_k=10)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from pymilvus import MilvusClient, DataType

logger = logging.getLogger(__name__)

# Collection 配置
COLLECTION_NAME = "mmrag_chunks"
VECTOR_DIM = 2048
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MILVUS_URI = str(PROJECT_ROOT / "data" / "milvus_lite" / "mmrag.db")

# 标量字段定义
SCALAR_FIELDS = [
    {"name": "doc_id", "datatype": DataType.VARCHAR, "max_length": 64},
    {"name": "chunk_type", "datatype": DataType.VARCHAR, "max_length": 16},
    {"name": "section", "datatype": DataType.VARCHAR, "max_length": 128},
    {"name": "page_start", "datatype": DataType.INT64},
    {"name": "page_end", "datatype": DataType.INT64},
    {"name": "content", "datatype": DataType.VARCHAR, "max_length": 4096},
    {"name": "image_path", "datatype": DataType.VARCHAR, "max_length": 512},
]


class MilvusStore:
    """Milvus 向量存储封装。

    Args:
        uri: Milvus 服务地址或 Milvus Lite 本地 db 文件路径。
        collection_name: Collection 名称。
    """

    def __init__(
        self,
        uri: str = DEFAULT_MILVUS_URI,
        collection_name: str = COLLECTION_NAME,
    ):
        self._uri = uri
        self._collection_name = collection_name
        self._client: MilvusClient | None = None

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------

    def connect(self) -> MilvusClient:
        """建立与 Milvus 的连接。

        Returns:
            MilvusClient 实例。
        """
        if self._client is not None:
            return self._client

        logger.info("连接 Milvus: %s", self._uri)
        self._prepare_lite_path()
        self._client = MilvusClient(
            uri=self._uri,
            timeout=30,
        )
        return self._client

    def _prepare_lite_path(self) -> None:
        """Milvus Lite 使用本地 db 文件，连接前确保父目录存在。"""
        if self._uri.startswith(("http://", "https://", "tcp://", "unix:")):
            return

        db_path = Path(self._uri).expanduser()
        if db_path.suffix:
            db_path.parent.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        """关闭连接。"""
        if self._client is not None:
            self._client.close()
            self._client = None

    # ------------------------------------------------------------------
    # Collection 管理
    # ------------------------------------------------------------------

    def create_collection(self, drop_existing: bool = False) -> None:
        """创建 Collection。

        Schema:
        - ``id`` (VARCHAR, 主键): chunk_id
        - ``vector`` (FLOAT_VECTOR, 2048d): embedding 向量
        - 以及 doc_id, chunk_type, section, page_start/end, content, image_path 等标量字段

        Args:
            drop_existing: 如果已存在同名 Collection 是否先删除。
        """
        client = self.connect()

        if self._collection_name in client.list_collections():
            if drop_existing:
                logger.info("删除现有 Collection: %s", self._collection_name)
                client.drop_collection(self._collection_name)
            else:
                logger.info("Collection %s 已存在，跳过创建", self._collection_name)
                return

        logger.info("创建 Collection: %s (dim=%d)", self._collection_name, VECTOR_DIM)

        # 构建 schema 描述
        schema = client.create_schema(
            auto_id=False,          # 使用自定义 chunk_id 作为主键
            enable_dynamic_field=False,
        )

        # 主键
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=128,
        )

        # 标量字段
        for field_def in SCALAR_FIELDS:
            schema.add_field(field_name=field_def["name"], **{
                k: v for k, v in field_def.items() if k != "name"
            })

        # 向量字段
        schema.add_field(
            field_name="vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=VECTOR_DIM,
        )

        client.create_collection(
            collection_name=self._collection_name,
            schema=schema,
        )
        logger.info("Collection %s 创建完成", self._collection_name)

    def build_index(
        self,
        field_name: str = "vector",
        index_type: str = "HNSW",
        metric_type: str = "COSINE",
        index_params: Optional[dict] = None,
    ) -> None:
        """为向量字段构建索引。

        Args:
            field_name: 向量字段名。
            index_type: 索引类型，默认 HNSW。
            metric_type: 距离度量，默认 COSINE。
            index_params: 索引参数，默认 ``{"M": 16, "efConstruction": 200}``。
        """
        client = self.connect()

        if index_params is None:
            index_params = {"M": 16, "efConstruction": 200}

        milvus_index_params = MilvusClient.prepare_index_params()
        milvus_index_params.add_index(
            field_name=field_name,
            index_type=index_type,
            metric_type=metric_type,
            params=index_params,
        )

        logger.info("构建索引: field=%s, type=%s, metric=%s, params=%s",
                    field_name, index_type, metric_type, index_params)

        client.create_index(
            collection_name=self._collection_name,
            index_params=milvus_index_params,
        )
        logger.info("索引构建完成")

    # ------------------------------------------------------------------
    # 数据操作
    # ------------------------------------------------------------------

    def insert(self, data: list[dict]) -> dict:
        """批量插入数据。

        Args:
            data: 每条包含 ``id``、``vector`` 及全部标量字段的字典列表。

        Returns:
            插入统计信息（insert_count 等）。
        """
        client = self.connect()
        logger.info("插入 %d 条数据到 %s", len(data), self._collection_name)
        result = client.upsert(
            collection_name=self._collection_name,
            data=data,
        )
        logger.info("插入完成: %s", result)
        return result

    def query(
        self,
        expr: str,
        output_fields: Optional[list[str]] = None,
        limit: int = 1000,
    ) -> list[dict]:
        """按标量条件查询数据。

        Args:
            expr: Milvus 标量过滤表达式。
            output_fields: 需要返回的字段，允许包含向量字段 ``vector``。
            limit: 最大返回条数。

        Returns:
            查询结果列表。
        """
        client = self.connect()

        try:
            client.load_collection(collection_name=self._collection_name)
        except Exception:
            pass

        if output_fields is None:
            output_fields = [f["name"] for f in SCALAR_FIELDS] + ["id"]

        return client.query(
            collection_name=self._collection_name,
            filter=expr,
            output_fields=output_fields,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: list[float] | np.ndarray,
        top_k: int = 10,
        expr: Optional[str] = None,
        output_fields: Optional[list[str]] = None,
        search_params: Optional[dict] = None,
    ) -> list[list[dict]]:
        """向量检索。

        Args:
            query_vector: 查询向量，shape (2048,)。
            top_k: 返回数量。
            expr: 标量过滤表达式，如 ``"chunk_type == 'text'"``。
            output_fields: 需要返回的标量字段列表。
            search_params: 检索参数，HNSW 默认 ``{"ef": 64}``。

        Returns:
            二维列表，第一维为查询数量，第二维为 top_k 结果。
        """
        client = self.connect()

        # 确保 Collection 已加载到内存
        try:
            client.load_collection(collection_name=self._collection_name)
        except Exception:
            pass  # 已加载则忽略

        if output_fields is None:
            output_fields = [f["name"] for f in SCALAR_FIELDS] + ["id"]

        if search_params is None:
            search_params = {"ef": 64}

        # MilvusClient.search 要求 query_vector 为 list of list
        if isinstance(query_vector, np.ndarray):
            query_vector = query_vector.tolist()
        if not isinstance(query_vector[0], list):
            query_vector = [query_vector]

        return client.search(
            collection_name=self._collection_name,
            data=query_vector,
            limit=top_k,
            filter=expr,
            output_fields=output_fields,
            search_params={"metric_type": "COSINE", "params": search_params},
        )

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """获取 Collection 统计信息。

        Returns:
            包含 num_entities 等字段的字典。
        """
        client = self.connect()
        try:
            stats = client.get_collection_stats(self._collection_name)
            return stats
        except Exception:
            # 降级：用 query 计数
            try:
                res = client.query(
                    self._collection_name,
                    filter="id != ''",
                    output_fields=["count(*)"],
                )
                return {"num_entities": len(res)}
            except Exception:
                return {"num_entities": "unknown"}

    def collection_exists(self) -> bool:
        """检查 Collection 是否存在。"""
        client = self.connect()
        return self._collection_name in client.list_collections()

    def drop_collection(self) -> None:
        """删除 Collection。"""
        client = self.connect()
        if self._collection_name in client.list_collections():
            client.drop_collection(self._collection_name)
            logger.info("已删除 Collection: %s", self._collection_name)


# ---------------------------------------------------------------------------
# 单文件测试入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    store = MilvusStore()

    # 检查连接
    client = store.connect()
    collections = client.list_collections()
    print(f"已有 Collections: {collections}")

    # 创建测试 Collection
    store.create_collection(drop_existing=True)
    store.build_index()
    print(f"Collection {COLLECTION_NAME} 统计: {store.get_stats()}")
