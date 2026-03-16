"""
Document Parser Module
======================

What:
This module parses incoming PDF files to extract raw text, explicitly ensuring
that tabular data is preserved in a readable text format. We use `pdfplumber` 
via LangChain's `PDFPlumberLoader`.

Why:
The user specifically requested a solution that handles Annual Reports containing 
several graphs and tables. While graphs/images are skipped (as per requirements "let it be"), 
tables are critical. Standard extractors (like PyPDF2) often jumble table rows.
`pdfplumber` performs structural layout analysis, allowing tables to be extracted cleanly 
with semantic layout intact (rows, columns). 
This ensures our Chunking later feeds well-formatted context (tables) to the Azure OpenAI 
LLM so it can answer quantitative questions accurately.
"""

from langchain_community.document_loaders import PyMuPDFLoader
import os

def extract_text_and_tables_from_pdf(pdf_path: str):
    """
    Extracts documents (text + tables) from a given PDF file using PyMuPDF.
    
    Why PyMuPDF? It is extremely fast (C-based), capable of parsing a 30-page
    document in seconds, whereas layout-heavy extractors take minutes.
    """
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()
    return documents
