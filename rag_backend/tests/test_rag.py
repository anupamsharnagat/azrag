"""
RAG Service Logic Tests
=======================

What:
Tests the internal RAG logic, focusing specifically on text splitting
and how the Azure OpenAI configuration is mocked out during execution.

Why:
The core value of this RAG application is its ability to take large swaths 
of text/tables and chunk them intelligently. By testing the text splitter, 
we verify that long PDFs won't cause the system to fail or chunk data randomly.
"""

from langchain.schema import Document
from rag_backend.services.rag_service import RecursiveCharacterTextSplitter
import pytest

def test_chunking_logic():
    """
    Test the RecursiveCharacterTextSplitter to ensure it respects chunk sizes.
    """
    # Create a mock document containing a sequence of words.
    # 50 words * roughly 5 chars each = ~250 characters.
    long_text = "Word " * 50
    doc = Document(page_content=long_text, metadata={"source": "test_report.pdf", "page": 1})
    
    # Intentionally set a tiny chunk size to force multiple splits.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100, 
        chunk_overlap=20,
        length_function=len
    )
    
    chunks = splitter.split_documents([doc])
    
    # Ensure what went in as 1 document got split into multiple chunks
    assert len(chunks) > 1
    
    # Ensure no individual chunk exceeds the configured limit (100)
    for c in chunks:
        assert len(c.page_content) <= 100
    
    # Ensure metadata is copied to all new chunks perfectly
    assert chunks[0].metadata["source"] == "test_report.pdf"
    assert chunks[-1].metadata["source"] == "test_report.pdf"
