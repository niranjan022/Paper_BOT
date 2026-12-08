from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Sequence

import cohere  # pyright: ignore[reportMissingImports]
from dotenv import load_dotenv


logger = logging.getLogger(__name__)

_COHERE_ERROR_TYPES = (
    cohere.BadRequestError,
    cohere.ClientClosedRequestError,
    cohere.ForbiddenError,
    cohere.GatewayTimeoutError,
    cohere.InternalServerError,
    cohere.InvalidTokenError,
    cohere.NotFoundError,
    cohere.NotImplementedError,
    cohere.ServiceUnavailableError,
    cohere.TooManyRequestsError,
    cohere.UnauthorizedError,
    cohere.UnprocessableEntityError,
)


class EmbeddingModel(ABC):
    @abstractmethod
    def embed(self, texts: Sequence[str], input_type: str = "search_document") -> list[list[float]]:
        raise NotImplementedError


class CohereEmbedder(EmbeddingModel):
    """Generate embeddings through Cohere while keeping the API key outside source code.

    The embedder is isolated in its own module so the rest of the pipeline can
    stay focused on document processing and vector storage.
    """

    def __init__(self, model: str = "embed-v4.0", api_key: str | None = None, batch_size: int = 96) -> None:
        load_dotenv()

        logger.info("Initializing Cohere embedding model...")
        logger.info("Embedding model: %s", model)

        resolved_api_key = api_key or os.getenv("COHERE_API_KEY")
        if not resolved_api_key:
            logger.error("COHERE_API_KEY is missing. Set it in your environment or .env file.")
            raise EnvironmentError("COHERE_API_KEY is missing")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self.model = model
        self.batch_size = batch_size
        self.client = cohere.ClientV2(api_key=resolved_api_key)

    def embed(self, texts: Sequence[str], input_type: str = "search_document") -> list[list[float]]:
        if not texts:
            raise ValueError("No texts were provided for embedding generation")

        chunk_texts = list(texts)
        for index, text in enumerate(chunk_texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk text at position {index} is empty. Empty chunks are not sent to Cohere.")

        logger.info("Number of texts being embedded: %d", len(chunk_texts))

        all_embeddings: list[list[float]] = []
        total_batches = (len(chunk_texts) + self.batch_size - 1) // self.batch_size

        for batch_number, batch_start in enumerate(range(0, len(chunk_texts), self.batch_size), start=1):
            batch_texts = chunk_texts[batch_start : batch_start + self.batch_size]
            logger.info(
                "Sending batch %d/%d to Cohere embedding API...",
                batch_number,
                total_batches,
            )

            try:
                response = self.client.embed(
                    model=self.model,
                    texts=batch_texts,
                    input_type=input_type,
                    embedding_types=["float"],
                )
            except _COHERE_ERROR_TYPES as exc:
                error_message = str(exc)
                logger.error("Failed to generate embeddings: %s", error_message)
                raise RuntimeError(f"Failed to generate embeddings: {error_message}") from exc
            except Exception as exc:  # pragma: no cover - defensive fallback for SDK/network issues
                error_message = str(exc)
                logger.error("Failed to generate embeddings: %s", error_message)
                raise RuntimeError(f"Failed to generate embeddings: {error_message}") from exc

            batch_embeddings = list(response.embeddings.float)
            if len(batch_embeddings) != len(batch_texts):
                raise RuntimeError("Embedding count mismatch: the number of embeddings did not match the number of chunks")

            all_embeddings.extend(batch_embeddings)

            logger.info("Batch %d/%d completed | Embeddings: %d", batch_number, total_batches, len(batch_embeddings))

        if len(all_embeddings) != len(chunk_texts):
            raise RuntimeError("Embedding count mismatch: the number of embeddings did not match the number of chunks")

        if not all_embeddings:
            raise RuntimeError("Cohere returned no embeddings")

        embedding_dimension = len(all_embeddings[0])
        if any(len(embedding) != embedding_dimension for embedding in all_embeddings):
            raise ValueError("Invalid embedding dimensions returned by Cohere")

        logger.info("Embeddings generated successfully.")
        logger.info("Number of embeddings: %d", len(all_embeddings))
        logger.info("Embedding dimension: %d", embedding_dimension)
        return all_embeddings


OpenAIEmbedder = CohereEmbedder