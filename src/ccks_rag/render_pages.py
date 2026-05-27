from __future__ import annotations

from pathlib import Path


def page_image_name(page: int, image_format: str = "jpeg") -> str:
    suffix = "jpg" if image_format.lower() in {"jpeg", "jpg"} else image_format.lower()
    return f"page_{page:04d}.{suffix}"


def render_pdf_page(
    pdf_path: str | Path,
    page: int,
    output_dir: str | Path,
    dpi: int = 200,
    image_format: str = "jpeg",
    jpeg_quality: int = 90,
) -> Path:
    """渲染 1-based 业务页码，底层 PyMuPDF 使用 0-based 索引。"""
    import fitz

    if page < 1:
        raise ValueError(f"业务页码必须从 1 开始: {page}")
    pdf = fitz.open(str(pdf_path))
    try:
        if page > pdf.page_count:
            raise ValueError(f"PDF 只有 {pdf.page_count} 页，无法渲染第 {page} 页")
        pixmap = pdf.load_page(page - 1).get_pixmap(dpi=dpi)
        output_path = Path(output_dir) / page_image_name(page, image_format)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if image_format.lower() in {"jpeg", "jpg"}:
            pixmap.save(str(output_path), jpg_quality=jpeg_quality)
        else:
            pixmap.save(str(output_path))
        return output_path
    finally:
        pdf.close()
