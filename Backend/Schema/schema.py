from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional


class ProcessPapersRequest(BaseModel):
    """Request to process uploaded papers."""
    pass


class QuestionRequest(BaseModel):
    """Request to ask a question."""
    question: str



class RetrievedChunkResponse(BaseModel):
    """Retrieved chunk with metadata."""
    text: str
    metadata: Dict[str, Any]
    score: float


class AnswerResponse(BaseModel):
    """Answer response with retrieved sources."""
    answer: str
    retrieved_chunks: List[RetrievedChunkResponse] = []


class EvaluationExample(BaseModel):
    """A question and its reference answer for RAG evaluation."""

    question: str = Field(min_length=1)
    ground_truth: str = Field(min_length=1)

    @field_validator("question", "ground_truth")
    @classmethod
    def require_non_blank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question and ground_truth must not be blank.")
        return value


class RAGEvaluationRequest(BaseModel):
    """Evaluation examples submitted to the RAG evaluation endpoint."""

    examples: List[EvaluationExample] = Field(min_length=1)


class EvaluationMetricScores(BaseModel):
    """Aggregate or per-example RAGAS scores."""

    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None


class RAGEvaluationExampleResult(BaseModel):
    """Generated RAG output and RAGAS scores for one evaluation example."""

    question: str
    ground_truth: str
    answer: str
    retrieved_contexts: List[str]
    scores: EvaluationMetricScores


class RAGEvaluationResponse(BaseModel):
    """Aggregate and per-example results from a RAGAS evaluation."""

    status: str
    total_examples: int
    metrics: EvaluationMetricScores
    results: List[RAGEvaluationExampleResult]


class PaperInfo(BaseModel):
    """Information about a processed paper."""
    filename: str
    title: Optional[str] = None
    chunks_count: int = 0
    processing_status: str = "processed"


class ProcessingStatusResponse(BaseModel):
    """Response containing processing status."""
    status: str
    papers_count: int
    chunks_count: int
    papers_info: List[PaperInfo]


class PapersListResponse(BaseModel):
    """Response containing list of processed papers."""
    papers: List[PaperInfo]
    total_chunks: int


class UploadedFileInfo(BaseModel):
    """Metadata for an uploaded file."""
    file_path: str
    size: int


class PaperUploadResponse(BaseModel):
    """Response after uploading a paper."""
    status: str
    count: int
    files: List[UploadedFileInfo]