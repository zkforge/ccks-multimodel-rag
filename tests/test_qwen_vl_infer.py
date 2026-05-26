import argparse
import unittest

from src.generation import qwen_vl_infer
from src.retrieval.search import SearchResult


def make_args(**overrides: object) -> argparse.Namespace:
    values = {
        "use_reranker": False,
        "top_k": 6,
        "recall_top_k": 30,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class QwenVLInferHelpersTest(unittest.TestCase):
    def test_resolve_retrieve_top_k_keeps_top_k_without_reranker(self) -> None:
        args = make_args(use_reranker=False, top_k=6, recall_top_k=30)

        self.assertEqual(qwen_vl_infer._resolve_retrieve_top_k(args), 6)

    def test_resolve_retrieve_top_k_uses_recall_top_k_with_reranker(self) -> None:
        args = make_args(use_reranker=True, top_k=6, recall_top_k=30)

        self.assertEqual(qwen_vl_infer._resolve_retrieve_top_k(args), 30)

    def test_parse_chunk_types_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "仅支持"):
            qwen_vl_infer._parse_chunk_types("text,video")

    def test_rerank_contexts_returns_top_k_when_disabled(self) -> None:
        args = make_args(use_reranker=False, top_k=1, recall_top_k=3)
        contexts = [
            SearchResult("c1", "CN1", "text", "", "a", None, 1, 1, 0.2),
            SearchResult("c2", "CN1", "text", "", "b", None, 1, 1, 0.1),
        ]

        self.assertEqual(qwen_vl_infer.rerank_contexts("问题", contexts, args), contexts[:1])


if __name__ == "__main__":
    unittest.main()
