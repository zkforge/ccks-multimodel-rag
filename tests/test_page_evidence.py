"""验证页码解析、PDF 页面渲染和页面证据构造。"""

from __future__ import annotations

from pathlib import Path

import fitz
from PIL import Image

from ccks_rag.evidence import EvidenceBuilder
from ccks_rag.jsonl import read_jsonl
from ccks_rag.mineru_reader import read_mineru_pages
from ccks_rag.render_pages import render_pdf_page
from ccks_rag.router import extract_page_number


def test_extract_page_number_uses_one_based_page_no() -> None:
    question = "在文件中第7页的示意图中，编号为1的部件位于哪个部件上方？"

    assert extract_page_number(question) == 7


def test_render_second_page_from_synthetic_pdf_is_really_second_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic.pdf"
    _write_color_pdf(pdf_path)

    image_path = render_pdf_page(pdf_path, page=2, output_dir=tmp_path / "pages", dpi=72)

    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        center = rgb.getpixel((rgb.width // 2, rgb.height // 2))
    assert center[1] > 180
    assert center[0] < 80
    assert center[2] < 80


def test_mineru_page_index_normalizes_zero_based_and_one_based(tmp_path: Path) -> None:
    zero_based_dir = tmp_path / "zero_based"
    one_based_dir = tmp_path / "one_based"
    zero_based_dir.mkdir()
    one_based_dir.mkdir()
    (zero_based_dir / "content_list.json").write_text(
        '[{"page_idx": 0, "text": "第一页"}, {"page_idx": 1, "text": "第二页"}]',
        encoding="utf-8",
    )
    (one_based_dir / "content_list.json").write_text(
        '[{"page": 1, "text": "第一页"}, {"page": 2, "text": "第二页"}]',
        encoding="utf-8",
    )

    assert sorted(read_mineru_pages(zero_based_dir)) == [1, 2]
    assert sorted(read_mineru_pages(one_based_dir)) == [1, 2]
    assert read_mineru_pages(zero_based_dir)[2][0].text == "第二页"
    assert read_mineru_pages(one_based_dir)[2][0].text == "第二页"


def test_build_page_evidence_includes_image_and_page_text(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    document = "doc.pdf"
    _write_color_pdf(tmp_path / "data" / "train" / "documents" / document)
    mineru_dir = tmp_path / "mineru" / "train" / document
    mineru_dir.mkdir(parents=True)
    (mineru_dir / "content_list.json").write_text(
        '[{"page": 2, "text": "第二页目标文本"}]',
        encoding="utf-8",
    )

    evidence = EvidenceBuilder(config).build(
        {"id": 1, "document": document, "question": "请回答第2页的问题。"},
        split="train",
    )

    assert evidence["page"] == 2
    assert evidence["page_text"] == "第二页目标文本"
    assert Path(evidence["image_path"]).exists()


def test_missing_mineru_or_page_is_logged(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    document = "doc.pdf"
    _write_color_pdf(tmp_path / "data" / "train" / "documents" / document)

    builder = EvidenceBuilder(config)
    try:
        builder.build({"id": 2, "document": document, "question": "请回答第3页的问题。"}, "train")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("缺失 MinerU 输出时应抛出异常")

    rows = read_jsonl(tmp_path / "work" / "logs" / "parse_errors.jsonl")
    assert rows[0]["id"] == 2
    assert rows[0]["document"] == document
    assert rows[0]["page"] == 3


def _write_color_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    document = fitz.open()
    try:
        for page_no, color in enumerate(colors, start=1):
            page = document.new_page(width=120, height=120)
            page.draw_rect(fitz.Rect(0, 0, 120, 120), color=color, fill=color)
            page.insert_text((20, 60), f"PAGE {page_no}", fontsize=16, color=(1, 1, 1))
        document.save(path)
    finally:
        document.close()


def _build_config(tmp_path: Path) -> dict[str, object]:
    return {
        "project": {"work_dir": str(tmp_path / "work")},
        "data": {
            "train_documents_dir": str(tmp_path / "data" / "train" / "documents"),
            "test_documents_dir": str(tmp_path / "data" / "test" / "documents"),
        },
        "mineru": {"output_root": str(tmp_path / "mineru")},
        "render": {
            "output_root": str(tmp_path / "pages"),
            "dpi": 72,
            "image_format": "jpeg",
            "jpeg_quality": 90,
        },
    }
