"""
Legal RAG Assistant — Model Context Protocol (MCP) Server

Run locally over stdio ($0 hosting cost):
    python -m backend.mcp_server

IMPORTANT: stdout is reserved exclusively for MCP JSON-RPC frames.
All application logs are routed strictly to stderr.
"""

import json
import logging
import sys
from typing import Any, Dict, List, Optional

# Route all logs to stderr before importing modules so stdout stays clean for stdio JSON-RPC
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("legal-rag-assistant")


@mcp.tool()
def list_documents() -> Dict[str, Any]:
    """List all currently indexed legal PDF documents with chunk counts and timestamps."""
    from backend.vector_store import load_manifest

    manifest = load_manifest()
    docs = list(manifest.get("documents", {}).values())
    return {
        "total_documents": len(docs),
        "total_chunks": sum(d.get("chunks_indexed", 0) for d in docs),
        "documents": docs,
    }


@mcp.tool()
def search_legal_clauses(
    query: str,
    filename: Optional[str] = None,
    top_k: int = 4,
    use_hybrid: bool = True,
) -> Dict[str, Any]:
    """
    Search indexed legal PDFs for clauses relevant to a query.

    Uses Hybrid RAG (FAISS semantic search + BM25 exact keyword/clause search fused with
    Reciprocal Rank Fusion) by default. Optionally scope results to a single filename.
    Returns structured {filename, page, score, snippet} items without calling an external LLM.
    """
    from backend.vector_store import hybrid_search

    safe_k = max(1, min(int(top_k), 20))
    scored = hybrid_search(
        query=query,
        k=safe_k,
        filename=filename,
        use_hybrid=use_hybrid,
    )
    results = [
        {
            "filename": doc.metadata.get("source", "Unknown Document"),
            "page": int(doc.metadata.get("page", 1)),
            "score": float(score),
            "snippet": doc.page_content.strip(),
        }
        for doc, score in scored
    ]
    return {
        "query": query,
        "mode": "hybrid_rrf" if use_hybrid else "dense_faiss",
        "filename_filter": filename,
        "results_count": len(results),
        "results": results,
    }


@mcp.tool()
def get_page_context(filename: str, page_number: int, window: int = 0) -> Dict[str, Any]:
    """
    Read the full text of a 1-indexed PDF page (plus optional neighboring pages via window=0..2).
    Use this after search_legal_clauses when a clause spans a chunk boundary or references definitions.
    """
    from backend.vector_store import get_page_text

    return get_page_text(filename=filename, page_number=int(page_number), window=int(window))


@mcp.tool()
def compare_contracts(
    topic: str,
    filenames: List[str],
    top_k_per_doc: int = 2,
) -> Dict[str, Any]:
    """
    Compare a legal topic (e.g., termination notice, liability cap, governing law)
    across multiple indexed contracts by retrieving top clauses separately per document.
    Prevents one document from crowding out another in global top-K retrieval.
    """
    from backend.vector_store import hybrid_search

    safe_k = max(1, min(int(top_k_per_doc), 5))
    comparison: Dict[str, List[Dict[str, Any]]] = {}

    for fname in filenames:
        scored = hybrid_search(
            query=topic,
            k=safe_k,
            filename=fname,
            use_hybrid=True,
        )
        comparison[fname] = [
            {
                "page": int(doc.metadata.get("page", 1)),
                "score": float(score),
                "snippet": doc.page_content.strip(),
            }
            for doc, score in scored
        ]

    return {
        "topic": topic,
        "documents_compared": len(filenames),
        "comparison": comparison,
    }


@mcp.tool()
def ask_grounded_legal_qa(question: str) -> Dict[str, Any]:
    """
    Run the full Legal RAG pipeline (Hybrid retrieval + Groq primary LLM with Gemini fallback)
    using strict context-only prompt guardrails and temperature=0.1.
    Returns grounded answer and cited source snippets.
    """
    from backend.rag_chain import query_rag_chain

    return query_rag_chain(question.strip())


@mcp.resource("legal://documents")
def documents_resource() -> str:
    """Expose manifest.json of indexed legal PDFs as a live MCP resource."""
    from backend.vector_store import load_manifest

    return json.dumps(load_manifest(), indent=2)


@mcp.resource("legal://document/{filename}/outline")
def document_outline_resource(filename: str) -> str:
    """Expose page count and first-line heading preview per page for a specific PDF."""
    from backend.vector_store import get_document_outline

    return json.dumps(get_document_outline(filename), indent=2)


@mcp.prompt()
def audit_contract_risks(filename: str) -> str:
    """
    Reusable legal risk audit workflow prompt instructing connected MCP agents
    to verify 5 core contract areas with exact page citations.
    """
    return (
        f"Perform a structured, citation-grounded risk audit of the contract '{filename}'.\n"
        f"Use the MCP tools in this exact order:\n"
        f"1. Call `search_legal_clauses` (filtered to filename='{filename}') for each area:\n"
        f"   - Termination & Notice Period\n"
        f"   - Limitation of Liability & Caps\n"
        f"   - Indemnification Obligations\n"
        f"   - Intellectual Property Ownership\n"
        f"   - Governing Law & Jurisdiction\n"
        f"2. Whenever a snippet looks truncated or references another clause, call `get_page_context` "
        f"to read the full physical page.\n"
        f"3. Present findings in a table with columns: Area | Key Term | Risk Flag | Exact Citation [filename, p.X].\n"
        f"4. If any area is not found in the retrieved text, explicitly mark it 'Not found in document' — do not guess.\n"
        f"5. End with a note that this is informational analysis and not formal legal advice."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
