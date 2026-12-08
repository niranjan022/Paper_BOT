from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Sequence

import faiss
import numpy as np


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorStoreResult:
    faiss_index: faiss.Index
    chunks: List[Dict[str, object]]
    embedding_matrix: np.ndarray
    vector_to_metadata: List[Dict[str, object]]


def build_cache_key(input_path: str) -> str:
    """Create a stable cache key for a file or directory.

    The cache key changes when the path, size, or modification time changes so
    the stored vectors are refreshed when the source document is updated.
    """

    path = Path(input_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if path.is_file():
        stat = path.stat()
        cache_source = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
    else:
        parts: list[str] = [str(path)]
        for child in sorted(path.rglob("*")):
            if not child.is_file():
                continue
            stat = child.stat()
            parts.append(f"{child}|{stat.st_size}|{stat.st_mtime_ns}")
        cache_source = "\n".join(parts)

    return hashlib.sha256(cache_source.encode("utf-8")).hexdigest()


def get_cache_paths(input_path: str, cache_dir: str = ".paperbot_cache") -> tuple[Path, Path]:
    cache_key = build_cache_key(input_path)
    base_dir = Path(cache_dir)
    return base_dir / f"{cache_key}.index", base_dir / f"{cache_key}.json"


def save_vector_store_cache(
    input_path: str,
    index: faiss.Index,
    chunks: Sequence[Dict[str, object]],
    cache_dir: str = ".paperbot_cache",
) -> None:
    index_path, chunks_path = get_cache_paths(input_path, cache_dir=cache_dir)
    index_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))
    with chunks_path.open("w", encoding="utf-8") as file_handle:
        json.dump(list(chunks), file_handle, ensure_ascii=False, indent=2)


def load_vector_store_cache(
    input_path: str,
    cache_dir: str = ".paperbot_cache",
) -> tuple[faiss.Index, List[Dict[str, object]]] | None:
    index_path, chunks_path = get_cache_paths(input_path, cache_dir=cache_dir)
    if not index_path.exists() or not chunks_path.exists():
        return None

    index = faiss.read_index(str(index_path))
    with chunks_path.open("r", encoding="utf-8") as file_handle:
        chunks = json.load(file_handle)

    return index, chunks


def build_faiss_index(embeddings: Sequence[Sequence[float]] | np.ndarray, chunks: Sequence[Dict[str, object]]) -> VectorStoreResult:
    logger.info("Creating FAISS index...")

    embedding_rows = list(embeddings)
    if not embedding_rows:
        raise ValueError("No embeddings were provided for FAISS indexing")

    embedding_dimensions = {len(row) for row in embedding_rows}
    if len(embedding_dimensions) != 1:
        raise ValueError("Invalid embedding dimensions: all embeddings must have the same length")

    embedding_matrix = np.asarray(embedding_rows, dtype=np.float32)
    if embedding_matrix.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array. Received shape: {embedding_matrix.shape}")
    if len(chunks) != embedding_matrix.shape[0]:
        raise ValueError("The number of embeddings must match the number of chunks")

    if embedding_matrix.shape[1] <= 0:
        raise ValueError("Embedding dimension must be greater than zero")

    try:
        # FAISS expects a contiguous float32 matrix, so we convert explicitly here.
        vectors = np.ascontiguousarray(embedding_matrix)
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
    except Exception as exc:
        logger.error("FAISS index creation failed: %s", exc)
        raise

    vector_to_metadata = [chunk["metadata"] for chunk in chunks]

    logger.info("Vectors added to FAISS")
    return VectorStoreResult(
        faiss_index=index,
        chunks=list(chunks),
        embedding_matrix=embedding_matrix,
        vector_to_metadata=vector_to_metadata,
    )