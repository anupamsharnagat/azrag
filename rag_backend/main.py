"""
FastAPI Entry Point
===================

What:
This is the root application setup for FastAPI.
It initializes the FastAPI app, configures CORS for our frontend, 
and registers the API routing logic defined in `api/routes.py`.

Why:
CORSMiddleware enables our static frontend (which might be hosted on a separate 
domain or local port) to interact seamlessly with this API without browser 
security errors. Registering the router keeps `main.py` clean, serving only 
as the application bootstrapper.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag_backend.api.routes import router

app = FastAPI(
    title="Azure LangChain RAG API",
    description="API for parsing PDFs containing tables/text and querying via Azure OpenAI.",
    version="1.0.0"
)

# Enable CORS for the frontend application
# We allow all origins ('*') for development/demo ease, but in production, 
# this should be restricted to the specific frontend domain (e.g., your static web app).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register our RAG specific routes
app.include_router(router, prefix="/api")

@app.get("/")
def read_root():
    """
    Health check root API point.
    """
    return {"message": "Welcome to the Azure LangChain RAG API"}
