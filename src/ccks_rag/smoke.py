"""真实链路 smoke 测试辅助逻辑。

负责校验固定文档列表所需的 MinerU 输出、页面图、索引和 vLLM 配置，
并运行小规模端到端推理与评估。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ccks_rag.config import dump_config
from ccks_rag.evaluation import BertScoreFn, evaluate_predictions, write_metrics
from ccks_rag.jsonl import read_jsonl, write_jsonl
from ccks_rag.mineru import is_valid_mineru_output
from ccks_rag.render_pages import page_image_name
from ccks_rag.router import extract_page_number, route_question


RunnerFactory = Callable[[dict[str, Any]], Any]


def load_doc_list(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_real_smoke_inputs(config: dict[str, Any], rows: list[dict[str, Any]], doc_list: list[str], split: str = "train") -> None:
    if not doc_list:
        raise ValueError("smoke doc list 不能为空")
    selected = [row for row in rows if row["document"] in set(doc_list)]
    if not selected:
        raise ValueError("smoke doc list 没有匹配任何问题")
    missing: list[str] = []
    for document in doc_list:
        mineru_dir = Path(config["mineru"]["output_root"]) / split / document
        if not is_valid_mineru_output(mineru_dir):
            missing.append(f"MinerU 输出缺失或不可读: {mineru_dir}")
    for row in selected:
        page = extract_page_number(str(row.get("question", "")))
        if page is None:
            continue
        image_path = (
            Path(config["render"]["output_root"])
            / split
            / str(row["document"])
            / page_image_name(page, str(config["render"].get("image_format", "jpeg")))
        )
        if not image_path.exists():
            missing.append(f"页图缓存缺失: {image_path}")
    dense_path = Path(config["retrieval"]["database_path"])
    if not dense_path.exists():
        missing.append(f"dense 索引缺失: {dense_path}")
    if str(config["retrieval"].get("backend", "dense")) == "hybrid":
        sparse_path = Path(config["retrieval"]["bm25_index_path"])
        if not sparse_path.exists():
            missing.append(f"BM25 索引缺失: {sparse_path}")
    if not str(config.get("vllm", {}).get("base_url", "")).strip():
        missing.append("vLLM base_url 未配置")
    if missing:
        raise FileNotFoundError("\n".join(missing))
    validate_smoke_route_coverage(selected)


def validate_smoke_route_coverage(rows: list[dict[str, Any]]) -> None:
    routes = [str(route_question(str(row.get("question", "")))["type"]) for row in rows]
    has_visual = any(route in {"page_spatial", "page_component"} for route in routes)
    has_text = "text_qa" in routes
    has_supplement = "page_component" in routes
    if not (has_visual and has_text and has_supplement):
        raise ValueError(f"smoke doc list route 覆盖不足: {sorted(set(routes))}")


def run_real_smoke(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    doc_list: list[str],
    output_dir: str | Path,
    runner: Any,
    split: str = "train",
    bertscore_fn: BertScoreFn | None = None,
) -> dict[str, Path]:
    selected = [row for row in rows if row["document"] in set(doc_list)]
    validate_smoke_route_coverage(selected)
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    input_path = run_dir / "smoke_questions.jsonl"
    write_jsonl(input_path, selected)
    outputs = runner.run(input_path=input_path, split=split, output_dir=run_dir)
    metrics = evaluate_predictions(
        gold_rows=selected,
        prediction_rows=read_jsonl(outputs["predictions"]),
        trace_rows=read_jsonl(outputs["traces"]),
        bertscore_fn=bertscore_fn,
    )
    write_metrics(outputs["metrics"], metrics)
    dump_config(config, outputs["config"])
    return outputs
