"""vLLM OpenAI 兼容接口客户端。

封装文本与图文 chat/completions 请求构造、图片 data URL 编码、
重试和测试用 FakeVLLMClient。
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

import httpx


class VLLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        model: str = "ccks-qwen-vl",
        timeout: float = 120,
        max_retries: int = 1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        prompt: str,
        image_path: str | Path | None = None,
        temperature: float = 0,
        max_tokens: int = 128,
    ) -> dict[str, Any]:
        payload = self.build_payload(prompt, image_path, temperature, max_tokens)
        last_error: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                    response.raise_for_status()
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                    return {"content": content, "raw": data}
            except Exception as exc:  # pragma: no cover - 外部服务错误只需透传。
                last_error = exc
        raise RuntimeError(f"vLLM 请求失败: {last_error}") from last_error

    def build_payload(
        self,
        prompt: str,
        image_path: str | Path | None = None,
        temperature: float = 0,
        max_tokens: int = 128,
    ) -> dict[str, Any]:
        content: str | list[dict[str, Any]]
        if image_path is None:
            content = prompt
        else:
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}},
            ]
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }


class FakeVLLMClient:
    def __init__(self, answer: str = "fake answer", answers: list[str] | None = None) -> None:
        self.answer = answer
        self.answers = list(answers or [])
        self.requests: list[dict[str, Any]] = []

    def chat(self, prompt: str, image_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        self.requests.append({"prompt": prompt, "image_path": str(image_path) if image_path else None, **kwargs})
        content = self.answers.pop(0) if self.answers else self.answer
        return {"content": content, "raw": {"fake": True}}


def encode_image_data_url(path: str | Path) -> str:
    image_path = Path(path)
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
