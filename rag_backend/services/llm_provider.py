"""
LLM Provider Module
===================

What:
This module initializes the LangChain connectors for Azure OpenAI.
It sets up the Language Model (Chat model gpt-4o-mini) and the Embedding model.

Why:
We must separate the Model initialization logic from our business logic (RAG pipeline).
By doing this, if we later decide to move from Azure OpenAI to basic OpenAI, 
or swap the embedding model, we only rewrite this specific module, adhering to 
the Single Responsibility Principle.

It dynamically retrieves API keys and Endpoints from our Key Vault service, 
ensuring sensitive data is never committed to source control.
"""

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from rag_backend.core.config import settings
import os

def get_llm():
    """
    Initializes and returns the Azure OpenAI Chat Model.
    
    Returns:
        AzureChatOpenAI: A configured LangChain chat model instance.
    """
    # Securely retrieve credentials from Azure Key Vault
    api_key = settings.get_secret("azure_openai_key_secret_name")
    endpoint = settings.get_secret("azure_openai_endpoint_secret_name")
    
    # Configure the Azure Chat OpenAI model
    # We use gpt-4o-mini as requested for a fast, economical choice for chat
    llm = AzureChatOpenAI(
        azure_deployment=settings.azure_openai_deployment_name,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=settings.azure_openai_api_version,
        temperature=0, # 0 for deterministic, factual responses from the RAG
    )
    return llm

def get_embeddings():
    """
    Initializes and returns the Azure OpenAI Embeddings Model.
    
    Returns:
        AzureOpenAIEmbeddings: A configured LangChain embedding model instance.
    """
    api_key = settings.get_secret("azure_openai_key_secret_name")
    endpoint = settings.get_secret("azure_openai_endpoint_secret_name")
    
    # Configure the Embeddings model
    # The embedding model is crucial for Vector Search (comparing user queries to documents)
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=settings.azure_openai_embeddings_deployment_name,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=settings.azure_openai_embeddings_api_version,
    )
    return embeddings
