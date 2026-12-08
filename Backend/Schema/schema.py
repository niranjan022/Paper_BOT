from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class ProcessPapersRequest(BaseModel):
    """Request to process uploaded papers."""
    pass

class QuestionRequest(BaseModel):
    """Request to ask a question."""
    question: str
    top_k: int = 5
    similarity_threshold: Optional[float] = None

class RetrievedChunkResponse(BaseModel):
    """Retrieved chunk with metadata."""
    text: str
    metadata: Dict[str, Any]
    score: float

class AnswerResponse(BaseModel):
    """Answer response with retrieved sources."""
    answer: str
    retrieved_chunks: List[RetrievedChunkResponse] = []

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