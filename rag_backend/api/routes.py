"""
API Routes Module
=================

What:
This module defines the RESTful endpoints for the FastAPI application.
- `POST /upload`: Handles the uploaded PDF, parses it, and builds the Vector DB.
- `POST /chat`: Receives a user query and returns the RAG-generated answer.

Why:
Exposing these via HTTP allows our frontend (or any external application) 
to securely trigger the RAG pipeline. By isolating this routing logic 
from the core RAG logic (in `rag_service.py`), we maintain a clean architecture 
that is easy to test and extend.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
import os
import shutil

from rag_backend.services.document_parser import extract_text_and_tables_from_pdf
from rag_backend.services.rag_service import create_and_save_vector_store, answer_query

router = APIRouter()

# Schema for incoming question requests
class ChatRequest(BaseModel):
    question: str

# Schema for outgoing answers
class ChatResponse(BaseModel):
    answer: str

# In-memory processing state for progress tracking
_processing_state = {
    "status": "idle",        # idle | processing | ready | error
    "progress": 0,
    "total_pages": 0,
    "chunks": 0,
    "doc_name": "",
    "error": "",
}

# Temporary directory to save uploaded files before processing
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.get("/status")
async def get_status():
    """Poll this endpoint to track upload/processing progress."""
    return _processing_state

async def _process_in_background(file_path: str, filename: str):
    """
    Background worker that handles the RAG pipeline steps.
    Updates the global _processing_state so the frontend can show progress.
    """
    global _processing_state
    try:
        # Step 1: Parse Document
        _processing_state.update({"status": "processing", "progress": 20})
        documents = extract_text_and_tables_from_pdf(file_path)
        _processing_state.update({"progress": 60, "total_pages": len(documents)})
        
        # Step 2: Chunk, Embed, and save to FAISS Vector Store
        total_chunks = create_and_save_vector_store(documents)
        
        _processing_state.update({
            "status": "ready",
            "progress": 100,
            "chunks": total_chunks
        })
    except Exception as e:
        _processing_state.update({"status": "error", "error": str(e)})
    finally:
        # Clean up the temporary PDF file to save space
        if os.path.exists(file_path):
            os.remove(file_path)

@router.post("/upload")
async def upload_pdf(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Endpoint to process an uploaded PDF file asynchronously.
    It returns immediately so the UI stays responsive, while a background
    task handles the heavy lifting.
    """
    global _processing_state
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    # Save the file to disk
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
    
    # Reset state and start background task
    _processing_state.update({
        "status": "processing", 
        "progress": 5, 
        "doc_name": file.filename, 
        "error": "",
        "chunks": 0
    })
    
    background_tasks.add_task(_process_in_background, file_path, file.filename)
    
    return {"message": "Processing started", "doc_name": file.filename}

@router.post("/ask", response_model=ChatResponse)
async def chat_with_document(request: ChatRequest):
    """
    Endpoint to answer questions based on the uploaded PDF.
    It queries the FAISS vector database to retrieve the most relevant chunks 
    and asks the LLM to form an answer.
    """
    if not request.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    try:
        # Pass query to RAG service
        answer = answer_query(request.question)
        return ChatResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")
