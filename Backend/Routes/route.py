from typing import Annotated

from fastapi import (
    APIRouter,
    HTTPException,
    File,
    UploadFile
)
from pydantic import WithJsonSchema
from Backend.Service.processing_state import state
import Backend.Schema.schema as schema
from Backend.Service.rag_build_service import rag_build_service
from pathlib import Path
from Backend.Service.file_loader_service import file_uploader_service
from Backend.Service.papers_service import papers_service
from Backend.Service.query_service import Query_engine
from Backend.evaluation.evaluation_rag import RAGEvaluationService


router = APIRouter()
BinaryUploadFile = Annotated[
    UploadFile,
    WithJsonSchema({"type": "string", "format": "binary"}),
]

@router.get("/health")
async def health_check():
    return {"status": "healthy"}

@router.post("/v1/upload",response_model=schema.PaperUploadResponse)
async def upload_paper(file: list[BinaryUploadFile] = File(...)):
    try:
        
        file_uploader = file_uploader_service()
        uploaded_files_info = await file_uploader.upload_files(file)
        
        if not uploaded_files_info:
            raise HTTPException(status_code=400, detail="No valid files were uploaded.")
        
        return schema.PaperUploadResponse(
            status="Uploaded successfully",
            count=len(uploaded_files_info),
            files=uploaded_files_info
        )
        
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

@router.post("/v1/process")
async def process_papers(request: schema.ProcessPapersRequest = None):
    try:
        if not state.temp_dir or not Path(state.temp_dir).exists():
            raise HTTPException(status_code=400, detail="No papers uploaded for processing.")
        
        rag_build = rag_build_service()
        rag_build.build_rag()
        
        return schema.ProcessingStatusResponse(
            status="Processing completed",
            papers_count=len(state.papers_info),
            chunks_count=len(state.chunks),
            papers_info= [
                schema.PaperInfo(**info) for info in state.papers_info
            ]
        )
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@router.get("/v1/papers")
async def list_papers():
    try:
        papers_service_instance = papers_service()
        papers_info = papers_service_instance.get_all_papers()
        
        if not papers_info:
            return schema.PapersListResponse(papers=[], total_chunks=0)
        
        return schema.PapersListResponse(
            papers=[schema.PaperInfo(**info) for info in papers_info],
            total_chunks=len(state.chunks)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error occurred while listing papers: {str(e)}")
    

@router.post("/v1/ask")
async def ask_question(request: schema.QuestionRequest):
    try:
        query_engine = Query_engine()
        answer_block= query_engine.query(request.question)
        
        if not answer_block:
            return schema.AnswerResponse(answer="No relevant information found.", retrieved_chunks=[])
        
        return schema.AnswerResponse(answer=answer_block[0], retrieved_chunks=answer_block[1])
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/v1/evaluate", response_model=schema.RAGEvaluationResponse)
async def evaluate_rag(request: schema.RAGEvaluationRequest):
    if (
        state.faiss_index is None
        or not state.chunks
        or state.embedding_model is None
        or state.llm is None
    ):
        raise HTTPException(
            status_code=400,
            detail="The RAG pipeline is not initialized. Upload and process papers before evaluation.",
        )

    try:
        evaluator = RAGEvaluationService()
        evaluation = await evaluator.evaluate(request.examples)
        return schema.RAGEvaluationResponse(**evaluation)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error occurred while evaluating the RAG: {str(e)}")


