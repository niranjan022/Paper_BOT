import sys
from pathlib import Path

from fastapi import FastAPI

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Backend.Routes.route import router as api_router
app = FastAPI()
app.include_router(api_router)

@app.get("/")
async def root():
    return {"message": "Welcome to the PaperBot API!"}