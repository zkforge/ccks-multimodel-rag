"""vLLM OpenAI 兼容接口客户端。

封装文本与图文 chat/completions 请求构造、图片 data URL 编码和重试。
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
        system_prompt: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.system_prompt = system_prompt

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
                    if response.is_error:
                        raise RuntimeError(
                            f"HTTP {response.status_code} {response.reason_phrase}: {response.text[:1000]}"
                        )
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
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": content})
        return {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

def encode_image_data_url(path: str | Path) -> str:
    image_path = Path(path)
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
