import unittest

from src.generation.qwen_vl_generator import build_answer_prompt, format_retrieved_contexts
from src.retrieval.search import SearchResult


class GenerationContextTest(unittest.TestCase):
    def test_format_retrieved_contexts_adds_source_and_truncates_content(self) -> None:
        contexts = [
            SearchResult(
                chunk_id="CN1_3",
                doc_id="CN1",
                chunk_type="text",
                section="发明内容",
                content="冷却通道用于降低导辊温度。",
                image_path=None,
                page_start=2,
                page_end=3,
                score=0.8,
            ),
            SearchResult(
                chunk_id="CN1_4",
                doc_id="CN1",
                chunk_type="text",
                section="具体实施方式",
                content="abcdefghij",
                image_path=None,
                page_start=4,
                page_end=4,
                score=0.7,
            ),
        ]

        context_text = format_retrieved_contexts(
            contexts,
            max_contexts=2,
            max_chars_per_context=5,
        )

        self.assertIn(
            "[上下文1] doc=CN1 | chunk=CN1_3 | section=发明内容 | page=2-3",
            context_text,
        )
        self.assertIn("冷却通道用...", context_text)
        self.assertIn(
            "[上下文2] doc=CN1 | chunk=CN1_4 | section=具体实施方式 | page=4-4",
            context_text,
        )
        self.assertIn("abcde...", context_text)

    def test_build_answer_prompt_omits_context_section_when_context_is_empty(self) -> None:
        prompt = build_answer_prompt("该装置的作用是什么？", "")

        self.assertIn("【我的问题】【该装置的作用是什么？】", prompt)
        self.assertNotIn("[上下文", prompt)
        self.assertIn("【任务】", prompt)
        self.assertIn("【约束】", prompt)
        self.assertIn("【输出】", prompt)
        self.assertIn("请只输出一行最终答案：", prompt)


if __name__ == "__main__":
    unittest.main()
