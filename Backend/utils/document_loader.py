from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDocument:
    source: str
    text: str


class DocumentLoader:
    """Load text documents from a file or directory.

    The current implementation reads plain text files, but the extension-based
    structure makes it easy to add PDF, DOCX, and other loaders later.
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".log", ".pdf", ".docx"}

    def load(self, input_path: str) -> List[LoadedDocument]:
        logger.info("Validating input path: %s", input_path)

        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {input_path}")

        if path.is_file():
            return [self._load_file(path)]

        if path.is_dir():
            documents = self._load_directory(path)
            if not documents:
                raise ValueError(f"No supported text documents were found in directory: {input_path}")
            return documents

        raise ValueError(f"Input path is neither a file nor a directory: {input_path}")

    def _load_directory(self, directory_path: Path) -> List[LoadedDocument]:
        logger.info("Directory detected: %s", directory_path)

        documents: List[LoadedDocument] = []
        for file_path in sorted(directory_path.rglob("*")):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                logger.warning("Skipping unsupported file type: %s", file_path)
                continue

            documents.append(self._load_file(file_path))

        return documents

    def _load_file(self, file_path: Path) -> LoadedDocument:
        logger.info("File found: %s", file_path)
        logger.info("Extracting text...")

        if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {file_path.suffix}. Supported types: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        try:
            text = self._extract_text(file_path)
        except ImportError as exc:
            logger.error("Missing dependency for %s: %s", file_path.suffix.lower(), exc)
            raise
        except OSError as exc:
            logger.error("Failed to read file %s: %s", file_path, exc)
            raise

        if not text.strip():
            raise ValueError(f"The document is empty: {file_path}")

        logger.info("Text extraction completed.")
        logger.info("Extracted characters: %d", len(text))
        return LoadedDocument(source=str(file_path), text=text)

    def _extract_text(self, file_path: Path) -> str:
        suffix = file_path.suffix.lower()

        if suffix in {".txt", ".md", ".rst", ".log"}:
            return file_path.read_text(encoding="utf-8", errors="replace")

        if suffix == ".pdf":
            return self._extract_pdf_text(file_path)

        if suffix == ".docx":
            return self._extract_docx_text(file_path)

        raise ValueError(f"Unsupported file type: {suffix}")

    def _extract_pdf_text(self, file_path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Install 'pypdf' to extract text from PDF files.") from exc

        reader = PdfReader(str(file_path))
        pages_text: List[str] = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text:
                pages_text.append(page_text)
            else:
                logger.warning("No text extracted from PDF page %d in %s", page_number, file_path)

        return "\n".join(pages_text)

    def _extract_docx_text(self, file_path: Path) -> str:
        try:
            from docx import Document
        except ImportError as exc:
            raise ImportError("Install 'python-docx' to extract text from DOCX files.") from exc

        document = Document(str(file_path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        return "\n".join(paragraphs)