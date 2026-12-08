from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence

import faiss
import numpy as np

from .embeddings_generator import EmbeddingModel


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    metadata: Dict[str, object]
    score: float


class Retriever:
    """Retrieve the most relevant chunks for a question using FAISS.

    This class only performs retrieval. It deliberately does not call Gemini so
    the question-answering step stays separated from vector search.
    """

    def __init__(self, index: faiss.Index, chunks: Sequence[Dict[str, object]], embedder: EmbeddingModel) -> None:
        self.index = index
        self.chunks = list(chunks)
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float | None = None,
    ) -> List[Dict[str, object]]:
        logger.info("Received user question.")

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if self.index.ntotal == 0:
            logger.info("FAISS index is empty; no chunks can be retrieved.")
            return []

        logger.info("Generating query embedding...")
        query_embeddings = self.embedder.embed([query], input_type="search_query")
        if len(query_embeddings) != 1:
            raise RuntimeError("Query embedding generation returned an unexpected number of vectors")

        query_vector = np.asarray(query_embeddings, dtype=np.float32)
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError(f"Query embedding must be a 2D matrix with one row. Received shape: {query_vector.shape}")

        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                f"Query embedding dimension {query_vector.shape[1]} does not match FAISS dimension {self.index.d}"
            )

        logger.info("Query embedding generated.")
        logger.info("Searching FAISS index...")

        search_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(np.ascontiguousarray(query_vector), search_k)

        retrieved_chunks: List[Dict[str, object]] = []
        for rank, (distance, chunk_index) in enumerate(zip(distances[0], indices[0]), start=1):
            if chunk_index < 0 or chunk_index >= len(self.chunks):
                continue

            if similarity_threshold is not None and distance > similarity_threshold:
                continue

            chunk = self.chunks[chunk_index]
            metadata = dict(chunk["metadata"])
            retrieved_chunk = {
                "text": chunk["text"],
                "metadata": metadata,
                "score": float(distance),
            }
            retrieved_chunks.append(retrieved_chunk)

            source = metadata.get("source", "unknown")
            chunk_id = metadata.get("chunk_id", chunk_index)
            logger.info("Chunk %s | Distance: %.4f | Source: %s", chunk_id, distance, source)

        logger.info("Retrieved top %d chunks.", len(retrieved_chunks))
        return retrieved_chunks