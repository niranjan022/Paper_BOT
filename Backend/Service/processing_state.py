"""In-memory state for the current paper-processing session."""

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from Backend.utils.embeddings_generator import EmbeddingModel
from Backend.utils.llm import GeminiLLM


class ProcessingState:
    def __init__(self) -> None:
        self.temp_dir: Optional[str] = None
        self.faiss_index: Optional[Any] = None
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[Any] = None
        self.vector_to_metadata: List[Dict[str, Any]] = []
        self.papers_info: List[Dict[str, Any]] = []
        self.embedding_model: Optional[EmbeddingModel] = None
        self.llm: Optional[GeminiLLM] = None

    def reset(self) -> None:
        if self.temp_dir and Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir)

        self.temp_dir = None
        self.faiss_index = None
        self.chunks = []
        self.embeddings = None
        self.vector_to_metadata = []
        self.papers_info = []


# One shared in-memory state instance for this server process.
state = ProcessingState()