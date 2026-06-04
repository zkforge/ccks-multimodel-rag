"""验证 chunk 构建、dense store 写入和文档内检索过滤。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ccks_rag.chunking import build_document_chunks, get_chunk_by_id, load_chunks, upsert_chunks
from ccks_rag.milvus_store import DenseVectorStore


def test_chunk_schema_contains_split_document_page_and_type(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_mineru(config, "train", "doc-a.pdf", [{"page": 1, "text": "alpha beta gamma"}])

    chunk = build_document_chunks(config, "train", "doc-a.pdf")[0].asdict()

    assert {"chunk_id", "split", "document", "page", "chunk_type", "text"} <= set(chunk)
    assert chunk["split"] == "train"
    assert chunk["document"] == "doc-a.pdf"
    assert chunk["page"] == 1


def test_retrieval_filters_by_split_and_document(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = DenseVectorStore(tmp_path / "milvus.db")
    embedding = _KeywordEmbeddingModel()
    for split, document, text in [
        ("train", "doc-a.pdf", "alpha target"),
        ("train", "doc-b.pdf", "alpha other document"),
        ("test", "doc-a.pdf", "alpha other split"),
    ]:
        _write_mineru(config, split, document, [{"page": 1, "text": text}])
        store.upsert(build_document_chunks(config, split, document), embedding)

    results = store.search("alpha", split="train", document="doc-a.pdf", top_k=10, embedding_model=embedding)

    assert results
    assert {row["split"] for row in results} == {"train"}
    assert {row["document"] for row in results} == {"doc-a.pdf"}


def test_page_text_and_block_text_both_created(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_mineru(
        config,
        "train",
        "doc-a.pdf",
        [{"page": 1, "text": "alpha block"}, {"page": 1, "text": "beta block"}],
    )

    chunks = build_document_chunks(config, "train", "doc-a.pdf")

    assert {chunk.chunk_type for chunk in chunks} == {"page_text", "block_text"}


def test_text_loaded_from_chunk_store_by_chunk_id(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_mineru(config, "train", "doc-a.pdf", [{"page": 1, "text": "alpha chunk text"}])
    chunks = build_document_chunks(config, "train", "doc-a.pdf")
    upsert_chunks(config["chunks"]["output_path"], chunks)

    loaded = get_chunk_by_id(config["chunks"]["output_path"], chunks[0].chunk_id)

    assert loaded["text"] == chunks[0].text


def test_rebuild_same_document_is_idempotent(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_mineru(config, "train", "doc-a.pdf", [{"page": 1, "text": "alpha block"}])
    chunks = build_document_chunks(config, "train", "doc-a.pdf")

    upsert_chunks(config["chunks"]["output_path"], chunks)
    upsert_chunks(config["chunks"]["output_path"], chunks)

    rows = load_chunks(config["chunks"]["output_path"])
    assert len(rows) == len(chunks)
    assert len({row["chunk_id"] for row in rows}) == len(chunks)


def test_train_and_test_builds_append_without_overwrite(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_mineru(config, "train", "doc-a.pdf", [{"page": 1, "text": "train alpha"}])
    _write_mineru(config, "test", "doc-a.pdf", [{"page": 1, "text": "test alpha"}])

    upsert_chunks(config["chunks"]["output_path"], build_document_chunks(config, "train", "doc-a.pdf"))
    upsert_chunks(config["chunks"]["output_path"], build_document_chunks(config, "test", "doc-a.pdf"))

    rows = load_chunks(config["chunks"]["output_path"])
    assert {"train", "test"} <= {row["split"] for row in rows}


def test_chunk_id_is_globally_unique(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_mineru(config, "train", "doc-a.pdf", [{"page": 1, "text": "alpha block"}])
    _write_mineru(config, "train", "doc-b.pdf", [{"page": 1, "text": "alpha block"}])
    chunks = build_document_chunks(config, "train", "doc-a.pdf") + build_document_chunks(config, "train", "doc-b.pdf")

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert all("train:" in chunk_id and ":p0001:" in chunk_id for chunk_id in chunk_ids)


def test_chunking_never_reads_answer_field(tmp_path: Path) -> None:
    config = _config(tmp_path)
    sentinel = "SHOULD_NOT_ENTER_INDEX"
    _write_mineru(config, "train", "doc-a.pdf", [{"page": 1, "text": "alpha public text"}])
    (tmp_path / "train.jsonl").write_text(
        f'{{"id":1,"document":"doc-a.pdf","question":"问题","answer":"{sentinel}"}}\n',
        encoding="utf-8",
    )
    chunks = build_document_chunks(config, "train", "doc-a.pdf")
    store = DenseVectorStore(tmp_path / "milvus.db")
    store.upsert(chunks, _KeywordEmbeddingModel())

    indexed = store.search("alpha", "train", "doc-a.pdf", 10, _KeywordEmbeddingModel())
    indexed_text = "\n".join(row["text"] for row in indexed)
    assert sentinel not in indexed_text
    assert all(sentinel not in chunk.text for chunk in chunks)


def _config(tmp_path: Path) -> dict[str, object]:
    return {
        "mineru": {"output_root": str(tmp_path / "mineru")},
        "chunks": {
            "output_path": str(tmp_path / "chunks.jsonl"),
            "min_block_chars": 1,
        },
        "retrieval": {"database_path": str(tmp_path / "milvus.jsonl")},
    }


def _write_mineru(config: dict[str, object], split: str, document: str, rows: list[dict[str, object]]) -> None:
    root = Path(config["mineru"]["output_root"]) / split / document  # type: ignore[index]
    root.mkdir(parents=True, exist_ok=True)
    text = "[" + ",".join(_json_row(row) for row in rows) + "]"
    (root / "content_list.json").write_text(text, encoding="utf-8")


def _json_row(row: dict[str, object]) -> str:
    import json

    return json.dumps(row, ensure_ascii=False)


class _KeywordEmbeddingModel:
    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        vocabulary = ["alpha", "target", "other", "train", "test", "public"]
        return [[float(text.count(token)) for token in vocabulary] for text in texts]
