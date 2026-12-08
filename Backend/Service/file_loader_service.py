from pathlib import Path
import tempfile
from typing import Any
from Backend.Service.processing_state import state
from fastapi import UploadFile


class file_uploader_service:
    
    
    async def upload_files(self, files: list[UploadFile]) -> list[dict[str, Any]]:
        
        state.reset()  # Reset the state before uploading new files
        
        state.temp_dir = tempfile.mkdtemp(prefix = "uploaded_files_")
        temp_file_path = Path(state.temp_dir)
        
        uploaded_files_info = []
        
        for file in files:
            if not file.filename:
                continue
            
            file_path = temp_file_path / file.filename
            
            with open(file_path, "wb") as writer:
                content = await file.read()
                writer.write(content)
                
            uploaded_files_info.append({ "file_path": str(file_path),"size": len(content) })
            
        return uploaded_files_info