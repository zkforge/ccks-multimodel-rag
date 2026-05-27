"""页面视觉问答执行器。

负责将页面图像、页文本和补充检索文本组织为多模态 prompt，
调用 vLLM 视觉接口并执行短答案重试与后处理。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ccks_rag.postprocess import clean_answer, needs_retry
from ccks_rag.prompts import build_visual_prompt


@dataclass(frozen=True)
class VisualQAResult:
    answer: str
    raw_answer: str
    retry_count: int
    prompt: str
    image_path: str
    latency_ms: float
    raw_response: dict[str, Any]


class VisualPageQA:
    def __init__(self, client: Any, config: dict[str, Any]) -> None:
        self.client = client
        self.config = config

    def answer(
        self,
        question: str,
        page_evidence: dict[str, Any],
        route: dict[str, Any],
        retrieved_texts: Iterable[str] | None = None,
    ) -> VisualQAResult:
        route_type = str(route["type"])
        image_path = str(page_evidence["image_path"])
        prompt = build_visual_prompt(
            question=question,
            page_text=str(page_evidence.get("page_text", "")),
            retrieved_texts=retrieved_texts,
        )
        max_answer_retries = int(self.config.get("vllm", {}).get("max_retries", 1))
        raw_answer = ""
        raw_response: dict[str, Any] = {}
        started = time.perf_counter()

        for retry_count in range(max_answer_retries + 1):
            response = self.client.chat(
                prompt=prompt,
                image_path=Path(image_path),
                temperature=float(self.config.get("vllm", {}).get("temperature", 0)),
                max_tokens=int(self.config.get("vllm", {}).get("max_tokens", 128)),
            )
            raw_response = dict(response.get("raw") or {})
            raw_answer = str(response.get("content", ""))
            if not self._should_retry(raw_answer, route_type):
                break
        else:  # pragma: no cover - for 循环正常不会走到这里，保留作类型兜底。
            retry_count = max_answer_retries

        latency_ms = (time.perf_counter() - started) * 1000
        return VisualQAResult(
            answer=clean_answer(raw_answer, route_type),
            raw_answer=raw_answer,
            retry_count=retry_count,
            prompt=prompt,
            image_path=image_path,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )

    def _should_retry(self, answer: str, route_type: str) -> bool:
        generation = self.config.get("generation", {})
        if not generation.get("retry_on_empty", True) and not answer.strip():
            return False
        if not generation.get("retry_on_uncertain", True) and "无法确定" in answer:
            return False
        max_chars = int(generation.get("retry_on_too_long_chars", 80))
        return needs_retry(answer, route_type, max_chars=max_chars)
