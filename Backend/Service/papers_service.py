from Backend.Service.processing_state import state
from pathlib import Path

class papers_service:
    
    def get_all_papers(self):
        
        if not state.temp_dir or not Path(state.temp_dir).exists():
            return []
        
        return state.papers_info