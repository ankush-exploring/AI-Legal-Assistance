import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from backend.config import (
    INDEX_DIR,
    MANIFEST_PATH,
    UPLOADS_DIR,
)
from backend.document_loader import load_and_split_pdf

_embeddings_instance = None

def get_embeddings():
    """Returns singleton ultra-lightweight FastEmbedEmbeddings (ONNX runtime, ~50MB RAM)."""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = FastEmbedEmbeddings(
            model_name="BAAI/bge-small-en-v1.5"
        )
    return _embeddings_instance

def load_manifest() -> Dict:
    """Loads manifest.json or returns an empty manifest dictionary."""
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"documents": {}}

def save_manifest(manifest: Dict) -> None:
    """Persists manifest dictionary to manifest.json."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

def get_vector_store() -> Optional[FAISS]:
    """Loads existing FAISS index from disk if present."""
    index_file = INDEX_DIR / "index.faiss"
    if index_file.exists():
        try:
            embeddings = get_embeddings()
            return FAISS.load_local(
                folder_path=str(INDEX_DIR),
                embeddings=embeddings,
                allow_dangerous_deserialization=True
            )
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
            return None
    return None

def add_documents_to_index(chunks: List[Document], filename: str) -> int:
    """
    Adds new document chunks to the FAISS index (creating or updating it),
    persists index to data/faiss_index/, and updates manifest.json.
    """
    if not chunks:
        return 0

    embeddings = get_embeddings()
    vector_store = get_vector_store()

    if vector_store is None:
        vector_store = FAISS.from_documents(chunks, embeddings)
    else:
        vector_store.add_documents(chunks)

    # Persist updated FAISS index
    vector_store.save_local(folder_path=str(INDEX_DIR))

    # Update manifest
    manifest = load_manifest()
    manifest["documents"][filename] = {
        "filename": filename,
        "chunks_indexed": len(chunks),
        "uploaded_at": datetime.now().isoformat()
    }
    save_manifest(manifest)

    return len(chunks)

def delete_document_from_index(filename: str) -> Tuple[bool, str]:
    """
    Deletes a document:
    1. Removes PDF file from data/uploads/
    2. Removes entry from manifest.json
    3. Rebuilds FAISS index using remaining uploaded PDFs.
    """
    manifest = load_manifest()
    if filename not in manifest["documents"]:
        return False, f"Document '{filename}' is not in the index manifest."

    # Remove upload file if exists
    upload_file = UPLOADS_DIR / filename
    if upload_file.exists():
        upload_file.unlink()

    # Remove from manifest
    del manifest["documents"][filename]
    save_manifest(manifest)

    # Rebuild index from remaining files
    remaining_docs = manifest.get("documents", {})
    
    # Remove existing FAISS files
    faiss_file = INDEX_DIR / "index.faiss"
    pkl_file = INDEX_DIR / "index.pkl"
    if faiss_file.exists():
        faiss_file.unlink()
    if pkl_file.exists():
        pkl_file.unlink()

    if not remaining_docs:
        return True, f"Document '{filename}' deleted. Index is now empty."

    # Re-index remaining PDFs
    all_chunks: List[Document] = []
    embeddings = get_embeddings()
    
    for remaining_file in list(remaining_docs.keys()):
        file_path = UPLOADS_DIR / remaining_file
        if file_path.exists():
            chunks = load_and_split_pdf(file_path, remaining_file)
            all_chunks.extend(chunks)
            manifest["documents"][remaining_file]["chunks_indexed"] = len(chunks)

    save_manifest(manifest)

    if all_chunks:
        new_vector_store = FAISS.from_documents(all_chunks, embeddings)
        new_vector_store.save_local(folder_path=str(INDEX_DIR))

    return True, f"Document '{filename}' successfully deleted and index rebuilt."
