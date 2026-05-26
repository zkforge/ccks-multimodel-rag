import unittest

import numpy as np

from src.retrieval.search import Retriever


class FakeEmbedder:
    def encode(self, inputs: list[str], show_progress: bool = False) -> np.ndarray:
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


class FakeStore:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.queries: list[dict] = []

    def query(
        self,
        expr: str,
        output_fields: list[str],
        limit: int,
    ) -> list[dict]:
        self.queries.append({
            "expr": expr,
            "output_fields": output_fields,
            "limit": limit,
        })
        return self.rows


def make_row(
    chunk_id: str,
    content: str,
    vector: list[float],
    *,
    chunk_type: str = "text",
) -> dict:
    return {
        "id": chunk_id,
        "doc_id": "CN1",
        "chunk_type": chunk_type,
        "section": "摘要",
        "page_start": 1,
        "page_end": 1,
        "content": content,
        "image_path": "",
        "vector": vector,
    }


class HybridSearchTest(unittest.TestCase):
    def test_hybrid_search_uses_bm25_and_rrf_within_doc(self) -> None:
        rows = [
            make_row("dense-only", "支架和底座连接", [1.0, 0.0]),
            make_row("lexical-hit", "导辊内部设置冷却水通道", [0.8, 0.6]),
            make_row("weak", "普通连接件", [0.0, 1.0]),
        ]
        store = FakeStore(rows)
        retriever = Retriever(FakeEmbedder(), store)  # type: ignore[arg-type]

        results = retriever.hybrid_search(
            query="导辊冷却",
            doc_id="CN1",
            top_k=2,
            chunk_types=["text"],
        )

        self.assertEqual([result.chunk_id for result in results], ["lexical-hit", "dense-only"])
        self.assertEqual(store.queries[0]["expr"], "doc_id == 'CN1' and (chunk_type == 'text')")

    def test_hybrid_search_requires_doc_id(self) -> None:
        retriever = Retriever(FakeEmbedder(), FakeStore([]))  # type: ignore[arg-type]

        with self.assertRaisesRegex(ValueError, "doc_id"):
            retriever.hybrid_search(query="导辊冷却")


if __name__ == "__main__":
    unittest.main()
