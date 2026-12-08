from __future__ import annotations

import logging
import os
from typing import Dict, Sequence

from dotenv import load_dotenv
from google import genai


logger = logging.getLogger(__name__)


class GeminiLLM:
    """Generate a context-grounded answer using Gemini.

    The prompt is intentionally restrictive so the model only answers from the
    retrieved chunks provided by the retriever.
    """

    SYSTEM_INSTRUCTION = (
        "You are a document question-answering assistant.\n\n"
        "Answer the user's question using ONLY the provided context.\n\n"
        "Rules:\n"
        "1. Use only information contained in the provided context.\n"
        "2. Do not use your pretrained knowledge to answer the question.\n"
        "3. Do not introduce facts that are not present in the context.\n"
        "4. Do not make unsupported assumptions.\n"
        "5. If the context does not contain enough information to answer the question, clearly state that the answer cannot be determined from the provided context.\n"
        "6. Do not fabricate information.\n"
        "7. Give a clear and concise answer.\n"
        "8. When possible, identify the source or relevant chunk from the provided metadata."
    )

    def __init__(self, model: str = "gemini-3.6-flash", api_key: str | None = None) -> None:
        load_dotenv()

        logger.info("Initializing Gemini model: %s", model)

        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_api_key:
            logger.error("GEMINI_API_KEY is missing. Set it in your environment or .env file.")
            raise EnvironmentError("GEMINI_API_KEY is missing")

        self.model = model
        self.client = genai.Client(api_key=resolved_api_key)

    def build_context(self, retrieved_chunks: Sequence[Dict[str, object]]) -> str:
        sections: list[str] = []
        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "unknown")
            chunk_id = metadata.get("chunk_id", index - 1)
            chunk_text = chunk.get("text", "")
            sections.append(
                f"--- Context {index} ---\n"
                f"Source: {source}\n"
                f"Chunk ID: {chunk_id}\n\n"
                f"{chunk_text}\n"
            )

        sections.append("--- End Context ---")
        return "\n".join(sections)

    def answer(self, question: str, context: str | Sequence[Dict[str, object]]) -> str:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        if isinstance(context, str):
            context_text = context
        else:
            if not context:
                return "The answer cannot be determined from the provided context."
            context_text = self.build_context(context)

        prompt = f"CONTEXT:\n{context_text}\n\nUSER QUESTION:\n{question}"

        logger.info("Sending context and question to Gemini...")
        try:
            interaction = self.client.interactions.create(
                model=self.model,
                system_instruction=self.SYSTEM_INSTRUCTION,
                input=prompt,
                generation_config={"temperature": 0.2},
            )
        except Exception as exc:  # pragma: no cover - SDK/network failure path
            logger.error("Failed to generate answer: %s", exc)
            raise RuntimeError(f"Failed to generate answer: {exc}") from exc

        answer_text = interaction.output_text.strip()
        if not answer_text:
            raise RuntimeError("Gemini returned an empty answer")

        logger.info("Gemini response generated successfully.")
        return answer_text