"""
API Unit Tests Module
=====================

What:
Tests the FastAPI endpoints (`/upload` and `/chat`) to ensure they handle HTTP 
requests, parameter missing errors, and valid responses correctly.

Why:
Testing the HTTP layer is critical to ensure our web contract does not break.
We mock the underlying RAG services because we don't want these tests to rely on 
actual Azure OpenAI calls or require a real PDF (which would be slow and brittle).
The API tests should purely verify our FastAPI configuration.
"""

from fastapi.testclient import TestClient
from rag_backend.main import app
import pytest
from unittest.mock import patch, MagicMock

# Create a synchronous test client for FastAPI
client = TestClient(app)

def test_read_root():
    """
    Test the base health check endpoint.
    """
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Azure LangChain RAG API"}

@patch('rag_backend.api.routes.extract_text_and_tables_from_pdf')
@patch('rag_backend.api.routes.create_and_save_vector_store')
def test_upload_pdf_success(mock_create_vector, mock_extract):
    """
    Test the PDF upload endpoint with mocked extraction and vector store logic.
    """
    # Setup our mocks
    mock_extract.return_value = ["mock_document_1", "mock_document_2"]
    mock_create_vector.return_value = 5  # mock 5 chunks indexed
    
    # Create an empty file-like string to act as the PDF
    file_content = b"dummy pdf content"
    files = {'file': ('test_report.pdf', file_content, 'application/pdf')}
    
    response = client.post("/api/upload", files=files)
    
    assert response.status_code == 200
    expected_response = {
        "message": "File processed successfully. Vector DB updated.",
        "filename": "test_report.pdf",
        "total_chunks_indexed": 5
    }
    assert response.json() == expected_response

def test_upload_non_pdf():
    """
    Ensure the upload endpoint rejects non-PDF files as requested.
    """
    files = {'file': ('test_image.png', b"dummy image", 'image/png')}
    response = client.post("/api/upload", files=files)
    
    assert response.status_code == 400
    assert "Only PDF files are supported" in response.json()["detail"]

@patch('rag_backend.api.routes.answer_query')
def test_chat_success(mock_answer_query):
    """
    Test the chat endpoint when provided a valid query.
    """
    # Mock the LLM RAG response
    mock_answer_query.return_value = "The annual revenue increased by 15% as seen in Table 3."
    
    response = client.post("/api/chat", json={"question": "What was the annual revenue increase?"})
    
    assert response.status_code == 200
    assert response.json() == {"answer": "The annual revenue increased by 15% as seen in Table 3."}

def test_chat_empty_question():
    """
    Test the chat endpoint rejection of empty queries.
    """
    response = client.post("/api/chat", json={"question": ""})
    assert response.status_code == 400
    assert "Question cannot be empty" in response.json()["detail"]
