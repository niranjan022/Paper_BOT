from Backend.Service.processing_state import state
from Backend.utils.retriever import Retriever
from Backend.config.configuration import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
class Query_engine:
    
    def query(self, query_text: str):
        
        if not state.faiss_index or not state.chunks:
            raise ValueError("The FAISS index or chunks are not available. Please ensure that the RAG build process has been completed successfully.")
        
        retriever = Retriever(
            index=state.faiss_index,
            chunks=state.chunks,
            embedder=state.embedding_model
        )
        
        relevant_chunks = retriever.retrieve(query = query_text,
            top_k = DEFAULT_TOP_K,
        similarity_threshold = DEFAULT_SIMILARITY_THRESHOLD,
        )
        
        if not relevant_chunks:
            return []
        
        answer_text = state.llm.answer(
            question = query_text,
            context = relevant_chunks,
        )
        
        return [answer_text, relevant_chunks]