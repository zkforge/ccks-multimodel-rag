import unittest

from src.retrieval.fusion import bm25_scores, reciprocal_rank_fusion, tokenize_for_bm25


class FusionTest(unittest.TestCase):
    def test_tokenize_for_bm25_keeps_chinese_and_model_tokens(self) -> None:
        tokens = tokenize_for_bm25("CN216066157U 的导辊-冷却结构")

        self.assertIn("cn216066157u", tokens)
        self.assertIn("导辊", tokens)
        self.assertIn("冷却", tokens)

    def test_bm25_scores_keyword_match_higher(self) -> None:
        scores = bm25_scores(
            query="导辊冷却",
            documents=[
                "支架和底座连接",
                "导辊内部设置冷却水通道",
            ],
        )

        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[1], 0)

    def test_reciprocal_rank_fusion_merges_by_key(self) -> None:
        dense = ["a", "b", "c"]
        bm25 = ["b", "d"]

        fused = reciprocal_rank_fusion(
            [dense, bm25],
            key=lambda item: item,
            rrf_k=60,
        )

        self.assertEqual([item for item, _ in fused], ["b", "a", "d", "c"])
        self.assertGreater(fused[0][1], fused[1][1])

    def test_reciprocal_rank_fusion_rejects_invalid_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "rrf_k"):
            reciprocal_rank_fusion([["a"]], key=lambda item: item, rrf_k=0)


if __name__ == "__main__":
    unittest.main()
