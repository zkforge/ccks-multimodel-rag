import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.retrieval.reranker import QwenVLReranker
from src.retrieval.search import SearchResult


def make_result(
    chunk_id: str,
    content: str,
    *,
    chunk_type: str = "text",
    image_path: str | None = None,
    score: float = 0.0,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="CN1",
        chunk_type=chunk_type,
        section="摘要",
        content=content,
        image_path=image_path,
        page_start=1,
        page_end=1,
        score=score,
    )


class FakeCrossEncoder:
    def __init__(self, scores: list[float]):
        self.scores = scores
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        pairs: list[tuple[str, Any]],
        batch_size: int,
        prompt: str,
    ) -> list[float]:
        self.calls.append({
            "pairs": pairs,
            "batch_size": batch_size,
            "prompt": prompt,
        })
        return self.scores


class QwenVLRerankerTest(unittest.TestCase):
    def test_rerank_sorts_by_cross_encoder_score_without_loading_model(self) -> None:
        reranker = object.__new__(QwenVLReranker)
        reranker._batch_size = 2
        reranker._prompt = "Retrieve patent chunks."
        reranker.model = FakeCrossEncoder([0.2, 0.9, 0.1])
        candidates = [
            make_result("c1", "低相关", score=0.8),
            make_result("c2", "高相关", score=0.1),
            make_result("c3", "无关", score=0.7),
        ]

        ranked = reranker.rerank("问题", candidates, top_k=2)

        self.assertEqual([item.chunk_id for item in ranked], ["c2", "c1"])
        self.assertEqual([item.score for item in ranked], [0.9, 0.2])
        self.assertEqual(candidates[1].score, 0.1)
        self.assertEqual(reranker.model.calls[0]["batch_size"], 2)
        self.assertEqual(reranker.model.calls[0]["prompt"], "Retrieve patent chunks.")
        self.assertEqual(
            reranker.model.calls[0]["pairs"],
            [("问题", "低相关"), ("问题", "高相关"), ("问题", "无关")],
        )

    def test_table_candidate_is_converted_to_text_before_rerank(self) -> None:
        result = make_result(
            "table-1",
            "<table><tr><td>部件</td><td>导辊</td></tr></table>",
            chunk_type="table",
        )

        document = QwenVLReranker._to_reranker_document(result)

        self.assertEqual(document, "部件\t导辊")

    def test_existing_image_candidate_keeps_image_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "figure.jpg"
            image_path.write_bytes(b"fake image bytes")
            expected_image_path = str(image_path.resolve())
            result = make_result(
                "image-1",
                "图1结构",
                chunk_type="image",
                image_path=str(image_path),
            )

            document = QwenVLReranker._to_reranker_document(result)

        self.assertEqual(document, {
            "text": "图1结构",
            "image": expected_image_path,
        })

    def test_missing_image_candidate_falls_back_to_text(self) -> None:
        result = make_result(
            "image-2",
            "图片说明",
            chunk_type="image",
            image_path="/tmp/mmrag-missing-image.jpg",
        )

        document = QwenVLReranker._to_reranker_document(result)

        self.assertEqual(document, "图片说明")


if __name__ == "__main__":
    unittest.main()
