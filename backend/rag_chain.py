from typing import List, Tuple, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from backend.config import GROQ_API_KEY, GROQ_MODEL, TOP_K
from backend.vector_store import get_vector_store, load_manifest

LEGAL_PROMPT_TEMPLATE = """You are a legal document assistant. Answer the user's question using ONLY the provided context below. 

Instructions:
1. Always cite which document and page number each fact or statement comes from (e.g. [Filename.pdf, Page X]).
2. If the answer cannot be found in the context below, state clearly: "The provided documents do not contain information to answer this question." Do not attempt to guess or hallucinate.
3. Do not provide formal legal advice — only summarize and explain what the context documents explicitly state.

Context:
{context}

Question: {question}

Answer:"""

def get_llm():
    """Returns ChatGroq LLM instance configured with user settings and API key."""
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is missing or not set in your .env file! "
            "Please open the .env file in VS Code and set your free Groq API key: GROQ_API_KEY=gsk_..."
        )

    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.1
    )

def query_rag_chain(question: str) -> Dict[str, Any]:
    """
    Queries the RAG chain:
    1. Loads FAISS index and retrieves top_k relevant text chunks.
    2. Formats prompt context.
    3. Invokes Groq Cloud LLM (llama-3.3-70b-versatile) to generate answer.
    4. Extracts source metadata (filename, page, snippet) for citation.
    """
    manifest = load_manifest()
    if not manifest.get("documents"):
        return {
            "answer": "No legal documents have been uploaded yet. Please upload one or more PDF contracts or legal documents using the sidebar upload tool first.",
            "sources": []
        }

    vector_store = get_vector_store()
    if vector_store is None:
        return {
            "answer": "Vector store index is missing or empty. Please upload a PDF document to generate index.",
            "sources": []
        }

    try:
        # Retrieve top K relevant chunks
        docs = vector_store.similarity_search(question, k=TOP_K)
    except Exception as e:
        raise RuntimeError(f"Error performing similarity search on vector store: {str(e)}")

    if not docs:
        return {
            "answer": "No relevant sections were found in the uploaded documents to answer your question.",
            "sources": []
        }

    # Format context string and build source citations list
    context_blocks = []
    sources = []

    for i, doc in enumerate(docs):
        filename = doc.metadata.get("source", "Unknown Document")
        page = doc.metadata.get("page", 1)
        snippet = doc.page_content.strip()

        context_blocks.append(f"--- Document: {filename} (Page {page}) ---\n{snippet}")
        sources.append({
            "filename": filename,
            "page": page,
            "snippet": snippet
        })

    context_str = "\n\n".join(context_blocks)

    prompt = ChatPromptTemplate.from_template(LEGAL_PROMPT_TEMPLATE)
    chain = prompt | get_llm() | StrOutputParser()

    try:
        raw_answer = chain.invoke({"context": context_str, "question": question})
    except Exception as e:
        if "GROQ_API_KEY" in str(e):
            raise e
        raise ConnectionError(
            f"Failed to query Groq API ({GROQ_MODEL}): {str(e)}. "
            "Please check your GROQ_API_KEY in .env and verify your internet connection."
        ) from e

    return {
        "answer": raw_answer.strip(),
        "sources": sources
    }
