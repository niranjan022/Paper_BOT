from __future__ import annotations

import logging
from typing import Dict, List


logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict[str, object]]:
    """Split text into overlapping chunks and attach chunk metadata."""

    logger.info("Starting text chunking...")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if not text:
        logger.info("No text available to chunk.")
        return []

    chunks: List[Dict[str, object]] = []
    step = chunk_size - chunk_overlap
    text_length = len(text)

    start_index = 0
    chunk_id = 0

    while start_index < text_length:
        end_index = min(start_index + chunk_size, text_length)
        chunk_text_value = text[start_index:end_index]

        if not chunk_text_value:
            break

        chunks.append(
            {
                "text": chunk_text_value,
                "metadata": {
                    "source": source,
                    "chunk_id": chunk_id,
                    "start_index": start_index,
                    "end_index": end_index,
                },
            }
        )

        logger.info("Chunk %d created | Characters: %d", chunk_id + 1, len(chunk_text_value))

        chunk_id += 1
        if end_index >= text_length:
            break
        start_index += step

    logger.info("Chunking completed.")
    logger.info("Total chunks: %d", len(chunks))
    return chunks