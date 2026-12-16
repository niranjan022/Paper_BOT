"""Configuration for ResearchNexus Frontend and Backend"""

# Backend Configuration
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_BASE_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"

# Frontend Configuration
FRONTEND_PORT = 8501
FRONTEND_HOST = "localhost"

# Processing Configuration
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = None

# API Configuration
API_TIMEOUT_SECONDS = 300  # 5 minutes
MAX_FILE_SIZE_MB = 50
SUPPORTED_FILE_TYPES = {".pdf", ".docx", ".txt", ".md", ".rst", ".log"}

# Embedding Configuration
EMBEDDING_MODEL = "embed-v4.0"
EMBEDDING_BATCH_SIZE = 96

# LLM Configuration
LLM_MODEL = "gemini-3.1-flash-lite"

# UI Configuration
SIDEBAR_EXPANDED = True
LAYOUT = "wide"
THEME = "light"

# Suggested Questions
SUGGESTED_QUESTIONS = [
    "🔍 Compare all uploaded papers",
    "🧠 What are the common methodologies?",
    "📊 Compare the results of all papers",
    "🔗 What relationships exist between the papers?",
    "⚠️ What are the common limitations?",
    "💡 What research gaps can be identified?",
]

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "[%(levelname)s] %(message)s"
