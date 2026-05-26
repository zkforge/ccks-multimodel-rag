"""
Qwen-VL 32B 问答推理 CLI。

单条问题：
    CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
        --document CN216066157U.pdf \
        --question "根据专利描述，该装置的主要功能是什么？"

批量 JSONL：
    CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python src/generation/qwen_vl_infer.py \
        --input-jsonl data/test/test.jsonl \
        --output-jsonl data/test/answers_qwen_vl.jsonl
        
    CUDA_VISIBLE_DEVICES=1,4,5,7 uv run python src/generation/qwen_vl_infer.py \
        --input-jsonl data/test/test.jsonl \
        --output-jsonl data/test/answers_qwen_vl_hybrid_rrf_rerank.jsonl \
        --use-hybrid \
        --rrf-k 60 \
        --use-reranker \
        --recall-top-k 30 \
        --top-k 6 \
        --rerank-batch-size 16
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch

# 支持直接 python src/generation/qwen_vl_infer.py 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.embedding.embedder import Embedder
from src.generation.qwen_vl_generator import (
    DEFAULT_QWEN_VL_MODEL_PATH,
    GenerationConfig,
    QwenVLGenerator,
)
from src.retrieval.milvus_client import MilvusStore
from src.retrieval.reranker import (
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RERANKER_PROMPT,
    QwenVLReranker,
)
from src.retrieval.search import Retriever, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_RETRIEVE_CHUNK_TYPES = ("text", "table", "image")

NOISY_LOGGERS = {
    "httpx": logging.WARNING,
    "httpcore": logging.WARNING,
    "huggingface_hub": logging.ERROR,
    "sentence_transformers": logging.ERROR,
    "transformers": logging.ERROR,
    "accelerate": logging.WARNING,
    "faiss": logging.WARNING,
    "pymilvus": logging.WARNING,
    "milvus_lite": logging.WARNING,
}


def retrieve_contexts(
    question: str,
    doc_id: str | None,
    top_k: int,
    retriever: Retriever,
    chunk_types: list[str],
    use_hybrid: bool = False,
    rrf_k: int = 60,
) -> list[SearchResult]:
    """从 Milvus 检索指定模态的上下文。"""
    if use_hybrid:
        return retriever.hybrid_search(
            query=question,
            top_k=top_k,
            chunk_types=chunk_types,
            doc_id=doc_id,
            rrf_k=rrf_k,
        )

    return retriever.search(
        query=question,
        top_k=top_k,
        chunk_types=chunk_types,
        doc_id=doc_id,
    )


def rerank_contexts(
    question: str,
    contexts: list[SearchResult],
    args: argparse.Namespace,
) -> list[SearchResult]:
    """按需用 Qwen3-VL-Reranker 对初召回上下文重排。"""
    if not args.use_reranker or not contexts:
        return contexts[:args.top_k]

    reranker = QwenVLReranker(
        model_name=args.reranker_model,
        device=args.reranker_device,
        batch_size=args.rerank_batch_size,
        prompt=args.reranker_prompt,
    )
    try:
        return reranker.rerank(
            query=question,
            candidates=contexts,
            top_k=args.top_k,
        )
    finally:
        del reranker
        torch.cuda.empty_cache()


def infer_one(
    question: str,
    generator: QwenVLGenerator,
    contexts: list[SearchResult],
    image_paths: list[str] | None,
    args: argparse.Namespace,
) -> str:
    """单条问题生成答案。"""
    return generator.answer(
        question=question,
        contexts=contexts,
        image_paths=image_paths,
        generation_config=GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        ),
        max_contexts=args.max_contexts,
        max_chars_per_context=args.max_context_chars,
    )


def run_single(args: argparse.Namespace) -> None:
    """单条问题推理。"""
    if not args.question:
        raise ValueError("单条推理必须传入 --question")

    doc_id = _resolve_doc_id(args)

    contexts: list[SearchResult] = []
    if not args.no_retrieve:
        if not doc_id:
            raise ValueError(
                "单条检索推理必须传入 --doc-id 或 --document，避免在全库中误召回。"
            )

        embedder = Embedder(device=args.embedder_device, batch_size=args.embed_batch_size)
        store = MilvusStore(uri=args.milvus_uri) if args.milvus_uri else MilvusStore()
        retriever = Retriever(embedder, store)
        retrieve_top_k = _resolve_retrieve_top_k(args)
        contexts = retrieve_contexts(
            question=args.question,
            doc_id=doc_id,
            top_k=retrieve_top_k,
            retriever=retriever,
            chunk_types=args.retrieve_chunk_types,
            use_hybrid=args.use_hybrid,
            rrf_k=args.rrf_k,
        )
        store.close()
        del retriever, store, embedder
        torch.cuda.empty_cache()
        contexts = rerank_contexts(
            question=args.question,
            contexts=contexts,
            args=args,
        )

    generator = QwenVLGenerator(
        model_path=args.model_path,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        max_pixels=args.max_pixels,
    )
    image_paths = _merge_image_paths(
        explicit_paths=args.image,
        retrieved_paths=_image_paths_from_contexts(
            contexts=contexts,
            max_images=args.max_retrieved_images,
        ),
    )
    answer = infer_one(
        question=args.question,
        generator=generator,
        contexts=contexts,
        image_paths=image_paths,
        args=args,
    )
    print(answer)


def run_batch(args: argparse.Namespace) -> None:
    """JSONL 批量推理。

    为降低显存压力，先完成全部上下文检索，再释放 embedding 模型，最后加载
    Qwen-VL 32B 逐条生成答案。
    """
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = _load_jsonl(input_path)
    logger.info("加载待推理样本: %d", len(samples))

    retrieved: list[list[SearchResult]] = []
    if args.no_retrieve:
        retrieved = [[] for _ in samples]
    else:
        embedder = Embedder(device=args.embedder_device, batch_size=args.embed_batch_size)
        store = MilvusStore(uri=args.milvus_uri) if args.milvus_uri else MilvusStore()
        retriever = Retriever(embedder, store)

        for idx, sample in enumerate(samples, start=1):
            question = sample["question"]
            doc_id = args.doc_id or _doc_id_from_sample(sample)
            if args.use_hybrid and not doc_id:
                raise ValueError(
                    f"混合检索需要 doc_id，样本 {sample.get('id', idx)} 缺少 document 字段"
                )
            retrieve_top_k = _resolve_retrieve_top_k(args)
            contexts = retrieve_contexts(
                question=question,
                doc_id=doc_id,
                top_k=retrieve_top_k,
                retriever=retriever,
                chunk_types=args.retrieve_chunk_types,
                use_hybrid=args.use_hybrid,
                rrf_k=args.rrf_k,
            )
            retrieved.append(contexts)
            if idx % 50 == 0:
                logger.info("检索进度: %d/%d", idx, len(samples))

        store.close()
        del retriever, store, embedder
        torch.cuda.empty_cache()

        if args.use_reranker:
            reranker = QwenVLReranker(
                model_name=args.reranker_model,
                device=args.reranker_device,
                batch_size=args.rerank_batch_size,
                prompt=args.reranker_prompt,
            )
            try:
                reranked: list[list[SearchResult]] = []
                for idx, (sample, contexts) in enumerate(zip(samples, retrieved), start=1):
                    reranked.append(reranker.rerank(
                        query=sample["question"],
                        candidates=contexts,
                        top_k=args.top_k,
                    ))
                    if idx % 50 == 0:
                        logger.info("重排进度: %d/%d", idx, len(samples))
                retrieved = reranked
            finally:
                del reranker
                torch.cuda.empty_cache()

    generator = QwenVLGenerator(
        model_path=args.model_path,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        max_pixels=args.max_pixels,
    )

    with output_path.open("w", encoding="utf-8") as f:
        for idx, (sample, contexts) in enumerate(zip(samples, retrieved), start=1):
            image_paths = _image_paths_from_contexts(
                contexts=contexts,
                max_images=args.max_retrieved_images,
            )
            answer = infer_one(
                question=sample["question"],
                generator=generator,
                contexts=contexts,
                image_paths=image_paths,
                args=args,
            )
            f.write(json.dumps(
                {"id": sample["id"], "answer": answer},
                ensure_ascii=False,
            ) + "\n")
            f.flush()

            if idx % 20 == 0:
                logger.info("生成进度: %d/%d", idx, len(samples))

    logger.info("批量推理完成: %s", output_path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _doc_id_from_sample(sample: dict[str, Any]) -> str | None:
    document = sample.get("document")
    if not document:
        return None
    return Path(str(document)).stem


def _parse_chunk_types(value: str) -> list[str]:
    """解析检索模态，避免拼写错误导致静默查空。"""
    allowed = set(DEFAULT_RETRIEVE_CHUNK_TYPES)
    chunk_types = [item.strip() for item in value.split(",") if item.strip()]
    if not chunk_types:
        raise ValueError("--retrieve-chunk-types 不能为空")

    invalid = [item for item in chunk_types if item not in allowed]
    if invalid:
        raise ValueError(
            "--retrieve-chunk-types 仅支持 "
            f"{','.join(DEFAULT_RETRIEVE_CHUNK_TYPES)}，收到: {','.join(invalid)}"
        )
    return chunk_types


def _image_paths_from_contexts(
    contexts: list[SearchResult],
    max_images: int,
) -> list[str]:
    """从召回结果中提取可用图片路径。

    图片入库可能存在空路径、旧路径或文件已清理的情况；这里只传真实存在的
    本地文件，避免生成阶段因 FileNotFoundError 中断批量推理。
    """
    if max_images <= 0:
        return []

    image_paths: list[str] = []
    seen: set[str] = set()
    for context in contexts:
        if len(image_paths) >= max_images:
            break
        if not context.image_path:
            continue

        path = Path(context.image_path).expanduser()
        if not path.exists():
            logger.debug("跳过不存在的召回图片: %s", path)
            continue

        resolved = str(path.resolve())
        if resolved in seen:
            continue

        seen.add(resolved)
        image_paths.append(resolved)

    return image_paths


def _merge_image_paths(
    explicit_paths: list[str] | None,
    retrieved_paths: list[str],
) -> list[str] | None:
    """合并手动图片和召回图片，保持顺序并去重。"""
    merged: list[str] = []
    seen: set[str] = set()

    for raw_path in list(explicit_paths or []) + retrieved_paths:
        path = Path(raw_path).expanduser()
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        merged.append(str(path))

    return merged or None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen-VL 32B 本地问答推理")

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--question", help="单条问题")
    input_group.add_argument("--input-jsonl", help="批量问题 JSONL，需包含 id/question/document")

    parser.add_argument("--output-jsonl", help="批量推理输出 JSONL")
    parser.add_argument("--model-path", default=DEFAULT_QWEN_VL_MODEL_PATH,
                        help=f"Qwen-VL 本地模型目录，默认 {DEFAULT_QWEN_VL_MODEL_PATH}")
    parser.add_argument("--image", action="append", default=None,
                        help="单条推理可传入一张或多张图片路径，可重复传参")

    parser.add_argument("--no-retrieve", action="store_true",
                        help="不使用 Milvus 检索，仅根据问题和图片生成")
    parser.add_argument("--milvus-uri", default=None,
                        help="Milvus Lite db 文件或服务 URI，不传则使用默认本地库")
    parser.add_argument("--doc-id", default=None,
                        help="限定检索文档 ID，如 CN216066157U")
    parser.add_argument("--document", default=None,
                        help="单条模式的 PDF 文件名，如 CN216066157U.pdf；会自动解析为 doc_id")
    parser.add_argument("--top-k", type=int, default=6,
                        help="检索条数")
    parser.add_argument("--recall-top-k", type=int, default=30,
                        help="启用 reranker 时的初召回候选数")
    parser.add_argument("--retrieve-chunk-types", default="text,table,image",
                        help="检索 chunk 类型，逗号分隔，如 text,table,image")
    parser.add_argument("--use-hybrid", action="store_true",
                        help="启用文档内 dense+BM25 混合检索，并用 RRF 融合")
    parser.add_argument("--rrf-k", type=int, default=60,
                        help="RRF 融合平滑参数，默认 60")
    parser.add_argument("--max-retrieved-images", type=int, default=2,
                        help="最多将多少张召回图片送入 Qwen-VL，0 表示不传召回图片")
    parser.add_argument("--max-contexts", type=int, default=6,
                        help="送入 Qwen-VL 的最大上下文条数")
    parser.add_argument("--max-context-chars", type=int, default=900,
                        help="单条上下文最大字符数")

    parser.add_argument("--embedder-device", default="cuda",
                        help="embedding 模型设备")
    parser.add_argument("--embed-batch-size", type=int, default=8,
                        help="查询 embedding batch size")
    parser.add_argument("--use-reranker", action="store_true",
                        help="启用 Qwen3-VL reranker 对初召回结果重排")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL,
                        help=f"reranker 模型名或本地路径，默认 {DEFAULT_RERANKER_MODEL}")
    parser.add_argument("--reranker-device", default="cuda",
                        help="reranker 模型设备")
    parser.add_argument("--rerank-batch-size", type=int, default=16,
                        help="reranker batch size，显存不足时设为 1")
    parser.add_argument("--reranker-prompt",
                        default=DEFAULT_RERANKER_PROMPT,
                        help="reranker 任务指令，建议使用英文")

    parser.add_argument("--device-map", default="auto",
                        help="Qwen-VL device_map，32B 推荐 auto")
    parser.add_argument("--torch-dtype", default="bfloat16",
                        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
                        help="Qwen-VL 推理精度")
    parser.add_argument("--attn-implementation", default="sdpa",
                        help="注意力实现，默认 sdpa")
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28,
                        help="图片最大像素，越大视觉细节越多但越耗显存")

    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--log-level", default="INFO")

    args = parser.parse_args()
    if args.input_jsonl and not args.output_jsonl:
        parser.error("批量模式必须传入 --output-jsonl")
    if args.input_jsonl and args.document:
        parser.error("批量模式不支持 --document；批量时从每条样本的 document 字段解析")
    try:
        args.retrieve_chunk_types = _parse_chunk_types(args.retrieve_chunk_types)
    except ValueError as exc:
        parser.error(str(exc))
    if args.question:
        args.question = _normalize_question(args.question)
    if args.use_reranker and args.recall_top_k < args.top_k:
        parser.error("--use-reranker 要求 --recall-top-k 大于等于 --top-k")
    if args.rrf_k <= 0:
        parser.error("--rrf-k 必须为正整数")
    return args


def _normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip()


def _resolve_doc_id(args: argparse.Namespace) -> str | None:
    if args.doc_id:
        return args.doc_id
    if args.document:
        return Path(args.document).stem
    return None


def _resolve_retrieve_top_k(args: argparse.Namespace) -> int:
    """启用 reranker 时扩大初召回，否则保持原 top_k 语义。"""
    return args.recall_top_k if args.use_reranker else args.top_k


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)

    if args.input_jsonl:
        run_batch(args)
    else:
        run_single(args)


def _configure_logging(log_level: str) -> None:
    """配置 CLI 日志，默认静默第三方模型加载和 HTTP 探测细节。"""
    level = getattr(logging, log_level.upper())
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if level > logging.DEBUG:
        for logger_name, logger_level in NOISY_LOGGERS.items():
            logging.getLogger(logger_name).setLevel(logger_level)

        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

        try:
            from transformers.utils import logging as transformers_logging

            transformers_logging.set_verbosity_error()
            transformers_logging.disable_progress_bar()
        except Exception:
            pass

        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass


if __name__ == "__main__":
    main()
