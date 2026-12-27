from pathlib import Path
from typing import List
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import BASE_DIR, MAX_UPLOAD_MB, UPLOADS_DIR
from backend.document_loader import load_and_split_pdf
from backend.guardrails import is_valid_pdf_header
from backend.models import (
    ChatRequest,
    ChatResponse,
    DocumentItem,
    DocumentListResponse,
    SourceItem,
    UploadResponse,
)
from backend.rag_chain import query_rag_chain
from backend.vector_store import (
    add_documents_to_index,
    delete_document_from_index,
    load_manifest,
    safe_upload_path,
)

app = FastAPI(
    title="Legal RAG Assistant",
    description="Privacy-first, offline Legal Document RAG Assistant powered by FastAPI, LangChain, FAISS & Ollama.",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = BASE_DIR / "frontend"

@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents():
    """List all currently indexed PDF documents and their metadata."""
    manifest = load_manifest()
    docs_dict = manifest.get("documents", {})
    
    documents = [
        DocumentItem(
            filename=item["filename"],
            chunks_indexed=item.get("chunks_indexed", 0),
            uploaded_at=item.get("uploaded_at", "")
        )
        for item in docs_dict.values()
    ]
    
    total_chunks = sum(doc.chunks_indexed for doc in documents)
    return DocumentListResponse(
        documents=documents,
        total_documents=len(documents),
        total_chunks=total_chunks
    )

@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload one or more PDF files, extract text per page with metadata, chunk, and index into FAISS."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            results.append({
                "status": "error",
                "filename": file.filename,
                "detail": "Only PDF files are supported."
            })
            continue

        try:
            file_path = safe_upload_path(file.filename)
            filename = file_path.name
        except ValueError as e:
            results.append({
                "status": "error",
                "filename": file.filename,
                "detail": str(e)
            })
            continue

        # Stream uploaded file with max size limit + %PDF- magic-byte validation
        max_bytes = MAX_UPLOAD_MB * 1024 * 1024
        bytes_written = 0
        try:
            first_chunk = await file.read(1024 * 1024)
            if not is_valid_pdf_header(first_chunk[:5]):
                results.append({
                    "status": "error",
                    "filename": filename,
                    "detail": "Invalid PDF file (missing %PDF- header)."
                })
                continue

            with open(file_path, "wb") as f:
                chunk = first_chunk
                while chunk:
                    bytes_written += len(chunk)
                    if bytes_written > max_bytes:
                        raise ValueError(f"File exceeds maximum size limit of {MAX_UPLOAD_MB} MB.")
                    f.write(chunk)
                    chunk = await file.read(1024 * 1024)
        except ValueError as ve:
            if file_path.exists():
                file_path.unlink()
            results.append({
                "status": "error",
                "filename": filename,
                "detail": str(ve)
            })
            continue
        except Exception as e:
            if file_path.exists():
                file_path.unlink()
            results.append({
                "status": "error",
                "filename": filename,
                "detail": f"Failed to save file: {str(e)}"
            })
            continue

        # Load text & split into chunks with page metadata
        try:
            chunks = load_and_split_pdf(file_path, filename)
            if not chunks:
                if file_path.exists():
                    file_path.unlink()
                results.append({
                    "status": "error",
                    "filename": filename,
                    "detail": "No readable text found in PDF."
                })
                continue

            chunks_count = add_documents_to_index(chunks, filename)
            results.append({
                "status": "success",
                "filename": filename,
                "chunks_indexed": chunks_count
            })
        except Exception as e:
            results.append({
                "status": "error",
                "filename": filename,
                "detail": f"Error indexing PDF: {str(e)}"
            })

    return {"results": results}

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Remove a document from the FAISS index, delete the file, and rebuild index."""
    success, message = delete_document_from_index(filename)
    if not success:
        raise HTTPException(status_code=444 if False else 404, detail=message)
    return {"status": "success", "message": message}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a natural-language legal query using RAG and return cited answer."""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        res = query_rag_chain(request.question.strip(), history=request.history)
        sources = [
            SourceItem(
                filename=s["filename"],
                page=s["page"],
                snippet=s["snippet"]
            )
            for s in res.get("sources", [])
        ]
        return ChatResponse(
            answer=res["answer"],
            sources=sources
        )
    except ConnectionError as ce:
        # Surfaced clear error when Ollama is offline or model is missing
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(ce)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while generating answer: {str(e)}"
        )

# Serve Frontend static assets
@app.get("/")
async def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/style.css")
async def serve_css():
    return FileResponse(FRONTEND_DIR / "style.css", media_type="text/css")

@app.get("/app.js")
async def serve_js():
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
