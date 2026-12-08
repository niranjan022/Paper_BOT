from Backend.Service.processing_state import state
from Backend.utils.embeddings_generator import CohereEmbedder
from Backend.utils.llm import GeminiLLM
from Backend.utils.document_loader import DocumentLoader
from Backend.utils.chunker import chunk_text
from Backend.utils.build_FAISS import build_faiss_index
from typing import List, Dict, Any
from pathlib import Path

class rag_build_service:
    
    def build_rag(self):
        
        state.embedding_model = CohereEmbedder()
        state.llm = GeminiLLM() 
        
        
        #step 1: Load the uploaded papers and extract text
        
        document_loader = DocumentLoader()
        loaded_documents = document_loader.load(state.temp_dir)
        
        all_chunks:List[Dict[str,Any]] = []
        for loaded_document in loaded_documents:
            document_chunks = chunk_text(loaded_document.text,source = loaded_document.source)
            all_chunks.extend(document_chunks)
            
            state.papers_info.append({
                "filename": Path(loaded_document.source).name,
                "title": Path(loaded_document.source).stem,
                "chunks_count": len(document_chunks),
                "processing_status": "processed",
            })
        
        if not all_chunks:
            raise ValueError("No valid text chunks were generated from the uploaded papers.")
        
        texts = [chunk["text"] for chunk in all_chunks]
        embeddings = state.embedding_model.embed(texts)
        
        vector_store_result = build_faiss_index(embeddings, all_chunks)
        
        state.faiss_index = vector_store_result.faiss_index
        state.chunks = vector_store_result.chunks
        state.embeddings = vector_store_result.embedding_matrix
        state.vector_to_metadata = vector_store_result.vector_to_metadata
        
        