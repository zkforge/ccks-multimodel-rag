"""文本问答执行器。

负责对文本检索候选进行 rerank、构造文本 prompt、调用 vLLM 文本接口，
并返回清洗后的答案及调试 trace 所需的中间信息。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ccks_rag.postprocess import clean_answer, needs_retry
from ccks_rag.prompts import build_text_prompt
from ccks_rag.reranker import Reranker


@dataclass(frozen=True)
class TextQAResult:
    answer: str
    raw_answer: str
    retry_count: int
    prompt: str
    latency_ms: float
    reranked: list[dict[str, Any]]
    raw_response: dict[str, Any]


class TextQA:
    def __init__(self, client: Any, reranker: Reranker, config: dict[str, Any]) -> None:
        self.client = client
        self.reranker = reranker
        self.config = config

    def answer(self, question: str, candidates: list[dict[str, Any]]) -> TextQAResult:
        top_k = int(self.config.get("retrieval", {}).get("rerank_top_k", 5))
        reranked = self.reranker.rerank(question, candidates, top_k=top_k)
        prompt = build_text_prompt(question, [str(item.get("text", "")) for item in reranked])
        max_answer_retries = int(self.config.get("vllm", {}).get("max_retries", 1))
        raw_answer = ""
        raw_response: dict[str, Any] = {}
        started = time.perf_counter()

        for retry_count in range(max_answer_retries + 1):
            response = self.client.chat(
                prompt=prompt,
                image_path=None,
                temperature=float(self.config.get("vllm", {}).get("temperature", 0)),
                max_tokens=int(self.config.get("vllm", {}).get("max_tokens", 128)),
            )
            raw_response = dict(response.get("raw") or {})
            raw_answer = str(response.get("content", ""))
            if not needs_retry(raw_answer, "text_qa", max_chars=int(self.config.get("generation", {}).get("retry_on_too_long_chars", 80))):
                break

        return TextQAResult(
            answer=clean_answer(raw_answer, "text_qa"),
            raw_answer=raw_answer,
            retry_count=retry_count,
            prompt=prompt,
            latency_ms=(time.perf_counter() - started) * 1000,
            reranked=reranked,
            raw_response=raw_response,
        )
