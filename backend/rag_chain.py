import logging
from typing import Any, Callable, Dict, List, Tuple
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from backend.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    TOP_K,
)
from backend.vector_store import get_vector_store, hybrid_search, load_manifest

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "gsk_your_groq_api_key_here",
    "your_gemini_api_key_here",
}

LEGAL_PROMPT_TEMPLATE = """You are a legal document assistant. Answer the user's question using ONLY the provided context below. 

Instructions:
1. Always cite which document and page number each fact or statement comes from (e.g. [Filename.pdf, Page X]).
2. If the answer cannot be found in the context below, state clearly: "The provided documents do not contain information to answer this question." Do not attempt to guess or hallucinate.
3. Do not provide formal legal advice — only summarize and explain what the context documents explicitly state.

Context:
{context}

Question: {question}

Answer:"""


def _is_configured(api_key: str) -> bool:
    """Returns True if an API key is non-empty and not a template placeholder."""
    return bool(api_key and api_key not in _PLACEHOLDER_KEYS)


def get_llm():
    """Returns primary ChatGroq LLM instance configured with user settings and API key."""
    if not _is_configured(GROQ_API_KEY):
        raise ValueError(
            "GROQ_API_KEY is missing or not set in your .env file! "
            "Please open the .env file and set your Groq API key: GROQ_API_KEY=gsk_..."
        )

    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.1,
    )


def get_gemini_llm():
    """Returns fallback ChatGoogleGenerativeAI (Gemini) LLM instance."""
    if not _is_configured(GEMINI_API_KEY):
        raise ValueError(
            "GEMINI_API_KEY is missing or not set in your .env file! "
            "Please set GEMINI_API_KEY to enable Gemini fallback."
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError(
            "langchain-google-genai is not installed. Run 'pip install -r requirements.txt' to enable Gemini fallback."
        ) from exc

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=0.1,
    )


def _invoke_with_fallback(prompt: ChatPromptTemplate, context_str: str, question: str) -> str:
    """
    Executes the RAG prompt against configured LLM providers in priority order:
    1. Primary: Groq (llama-3.3-70b-versatile)
    2. Fallback: Gemini (gemini-2.5-flash)
    """
    providers: List[Tuple[str, Callable[[], Any]]] = []
    if _is_configured(GROQ_API_KEY):
        providers.append((f"Groq ({GROQ_MODEL})", get_llm))
    if _is_configured(GEMINI_API_KEY):
        providers.append((f"Gemini ({GEMINI_MODEL})", get_gemini_llm))

    if not providers:
        raise ValueError(
            "Neither GROQ_API_KEY nor GEMINI_API_KEY is configured in your .env file! "
            "Please set at least one valid API key."
        )

    errors: List[str] = []
    parser = StrOutputParser()
    payload = {"context": context_str, "question": question}

    for idx, (provider_name, llm_factory) in enumerate(providers):
        try:
            chain = prompt | llm_factory() | parser
            return chain.invoke(payload)
        except Exception as exc:
            errors.append(f"{provider_name}: {exc}")
            if idx < len(providers) - 1:
                next_provider = providers[idx + 1][0]
                logger.warning("%s failed (%s). Falling back to %s.", provider_name, exc, next_provider)

    raise ConnectionError(
        "All configured LLM providers failed: " + " | ".join(errors)
    )


def query_rag_chain(question: str) -> Dict[str, Any]:
    """
    Queries the RAG chain:
    1. Loads FAISS index and retrieves top_k relevant text chunks.
    2. Formats prompt context.
    3. Invokes primary Groq LLM with automatic fallback to Gemini on failure.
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
        # Retrieve top K relevant chunks via Hybrid RAG (FAISS + BM25 + RRF)
        scored_docs = hybrid_search(question, k=TOP_K, vector_store=vector_store)
        docs = [doc for doc, _ in scored_docs]
    except Exception as e:
        raise RuntimeError(f"Error performing hybrid retrieval on vector store: {str(e)}")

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
    raw_answer = _invoke_with_fallback(prompt, context_str, question)

    return {
        "answer": raw_answer.strip(),
        "sources": sources
    }
