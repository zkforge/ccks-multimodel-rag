"""验证视觉问答路由、图文请求构造和答案重试清洗。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from ccks_rag.postprocess import clean_answer
from ccks_rag.router import route_question
from ccks_rag.visual_qa import VisualPageQA
from ccks_rag.vllm_client import VLLMClient


def test_page_spatial_route_uses_image_and_no_or_little_retrieval() -> None:
    route = route_question("在文件中第7页的示意图中，编号为1的部件位于哪个部件上方？")

    assert route["type"] == "page_spatial"
    assert route["needs_image"] is True
    assert route["page"] == 7
    assert route["retrieval_top_k"] <= 1


def test_vllm_request_contains_one_image_content_part(tmp_path: Path) -> None:
    image_path = _write_image(tmp_path / "page.jpg")
    payload = VLLMClient("http://127.0.0.1:8000/v1").build_payload("问题", image_path=image_path)

    content = payload["messages"][0]["content"]
    assert isinstance(content, list)
    assert [part["type"] for part in content] == ["text", "image_url"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_retry_on_empty_or_explanation_answer(tmp_path: Path) -> None:
    image_path = _write_image(tmp_path / "page.jpg")
    client = _ScriptedClient(answers=["", "因为图中可以看出，部件A在部件B上方。", "答案：部件A"])
    qa = VisualPageQA(
        client=client,
        config={
            "vllm": {"max_retries": 2, "temperature": 0, "max_tokens": 128},
            "generation": {"retry_on_too_long_chars": 80},
        },
    )

    result = qa.answer(
        question="第1页中部件A位于哪个部件上方？",
        page_evidence={"image_path": str(image_path), "page_text": "目标页文本"},
        route={"type": "page_spatial"},
    )

    assert result.answer == "部件A"
    assert result.retry_count == 2
    assert len(client.requests) == 3
    assert client.requests[0]["image_path"] == str(image_path)


def test_postprocess_removes_answer_prefix_and_references() -> None:
    answer = clean_answer("答案是：根据图中可知，部件A位于部件B上方。如图所示。", "page_spatial")

    assert answer == "部件A位于部件B上方"


def _write_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(path, format="JPEG")
    return path


class _ScriptedClient:
    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []

    def chat(self, prompt: str, image_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        self.requests.append({"prompt": prompt, "image_path": str(image_path) if image_path else None, **kwargs})
        content = self.answers.pop(0)
        return {"content": content, "raw": {"model": "local-test"}}
