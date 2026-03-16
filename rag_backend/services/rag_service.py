"""
RAG Service Module
==================

What:
This module orchestrates the core Retrieval-Augmented Generation (RAG) capabilities.
It handles text splitting (chunking) of the parsed documents, creating and managing
the Vector Store (FAISS), and executing the LangChain QA Retrieval Chain.

Why:
- RecursiveCharacterTextSplitter: We use this because it tries to split on paragraphs 
  and sentences before breaking words, which preserves the context of tables and text better 
  than blind character splitting.
- FAISS (Facebook AI Similarity Search): We use a local vector store to keep the solution 
  simple, fast, cost-effective for an interview/demo, and perfectly separated from the LLM logic.
- Retrieval QA Chain: This LangChain abstraction seamlessly takes a user's question, embeds it, 
  finds the top-K similar chunks in FAISS, and passes only those chunks to Azure OpenAI 
  as context to answer the question, mitigating hallucination and "context window too large" errors.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from rag_backend.services.llm_provider import get_llm, get_embeddings
import os

# Define the global FAISS vector store path for local persistence
VECTOR_DB_PATH = "local_faiss_index"

def create_and_save_vector_store(documents):
    """
    Takes a list of LangChain Documents, splits them into semantic chunks, 
    embeds them via Azure OpenAI, and saves them to a local FAISS vector database.
    
    Args:
        documents (List[Document]): The extracted pages from the PDF.
    """
    # 1. Text Splitting (Chunking)
    # Using a 1000 character chunk size with a 200 character overlap.
    # The overlap ensures that if a table or sentence is split across two chunks,
    # the LLM still has enough surrounding context to understand it globally.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    
    # 2. Embedding Connection
    embeddings = get_embeddings()
    
    # 3. Vector Database Creation & Persistence
    # FAISS will calculate the vector for every chunk using Azure OpenAI Embeddings
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTOR_DB_PATH)
    
    return len(chunks)

def answer_query(user_query: str) -> str:
    """
    Given a user query, retrieves the most relevant semantic chunks from the 
    FAISS vector store and uses Azure OpenAI (gpt-4o-mini) to generate a response.
    
    Args:
        user_query (str): The question asked by the user.
        
    Returns:
        str: The answer extracted from the document context.
    """
    # 1. Check if Vector Store exists
    if not os.path.exists(VECTOR_DB_PATH):
        return "Error: Document has not been uploaded or processed yet. Please upload a PDF first."
    
    # 2. Load FAISS and Vector Search
    embeddings = get_embeddings()
    # dangerous_deserialization is required explicitly in newer FAISS-Langchain versions 
    # to load local pickle files. Since we created it, it's safe.
    vector_store = FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # We turn the vector store into a retriever that fetches the top 4 most similar chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # 3. Define the LLM
    llm = get_llm()
    
    # 4. Define the Prompt explicitly
    # This system prompt enforces that the AI only uses the provided context (thus limiting hallucinations).
    system_prompt = (
        "You are an expert financial and data analyst assistant. "
        "Use the following pieces of retrieved context containing text and tables "
        "from an annual report to answer the user's question.\n\n"
        "If you don't know the answer or the context doesn't contain the information, "
        "just say that you don't know. Do not try to make up an answer.\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 5. Create the Chains
    # 'Stuff' chain means it's simply stuffing all the retrieved documents into the prompt Context.
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    
    # Links the retriever (FAISS) and the QA Chain (Prompt + LLM)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    # 6. Execute
    response = rag_chain.invoke({"input": user_query})
    
    # LangChain returns a dict with 'answer' containing the final string
    return response["answer"]
