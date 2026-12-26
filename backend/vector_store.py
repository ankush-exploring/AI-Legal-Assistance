import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
from fastembed import TextEmbedding
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from backend.config import (
    EMBED_MODEL,
    HYBRID_ENABLED,
    INDEX_DIR,
    MANIFEST_PATH,
    RRF_K,
    TOP_K,
    UPLOADS_DIR,
)
from backend.document_loader import load_and_split_pdf

logger = logging.getLogger(__name__)

_embeddings_instance = None
_vector_store_cache: Optional[FAISS] = None
_bm25_cache: Optional[Tuple[BM25Okapi, List[Document]]] = None

# Preserves legal clause references like "14.2", "section", "nda", "50000"
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def _invalidate_caches() -> None:
    """Clears in-memory FAISS and BM25 caches after index mutations."""
    global _vector_store_cache, _bm25_cache
    _vector_store_cache = None
    _bm25_cache = None


def safe_upload_path(filename: str) -> Path:
    """Sanitizes a filename and prevents path traversal outside UPLOADS_DIR."""
    clean_name = Path(filename).name
    if not clean_name or clean_name in {".", ".."}:
        raise ValueError(f"Invalid filename: {filename!r}")
    resolved = (UPLOADS_DIR / clean_name).resolve()
    if resolved.parent != UPLOADS_DIR.resolve():
        raise ValueError(f"Invalid upload path for filename: {filename!r}")
    return resolved


class _LocalFastEmbedAdapter(Embeddings):
    """Thin LangChain Embeddings adapter directly over fastembed.TextEmbedding (ONNX Runtime)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        # FastEmbed applies query formatting automatically for BGE models via query_embed when available
        if hasattr(self._model, "query_embed"):
            return next(iter(self._model.query_embed(text))).tolist()
        return next(iter(self._model.embed([text]))).tolist()


def get_embeddings():
    """Returns singleton ultra-lightweight FastEmbed ONNX embeddings instance."""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = _LocalFastEmbedAdapter(model_name=EMBED_MODEL)
    return _embeddings_instance


def load_manifest() -> Dict:
    """Loads manifest.json or returns an empty manifest dictionary."""
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to load manifest.json: %s", e)
    return {"documents": {}}


def save_manifest(manifest: Dict) -> None:
    """Persists manifest dictionary to manifest.json."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def get_vector_store(force_reload: bool = False) -> Optional[FAISS]:
    """Loads existing FAISS index from disk (cached in memory for fast repeated queries)."""
    global _vector_store_cache
    if _vector_store_cache is not None and not force_reload:
        return _vector_store_cache

    index_file = INDEX_DIR / "index.faiss"
    if index_file.exists():
        try:
            embeddings = get_embeddings()
            _vector_store_cache = FAISS.load_local(
                folder_path=str(INDEX_DIR),
                embeddings=embeddings,
                allow_dangerous_deserialization=True,
            )
            return _vector_store_cache
        except Exception as e:
            logger.error("Error loading FAISS index: %s", e)
            return None
    return None


def _get_all_docs(vector_store: FAISS) -> List[Document]:
    """Extracts all Document chunks stored inside LangChain's FAISS docstore."""
    docstore_dict = getattr(vector_store.docstore, "_dict", {})
    return list(docstore_dict.values())


def _get_bm25_index(vector_store: FAISS) -> Optional[Tuple[BM25Okapi, List[Document]]]:
    """Returns cached BM25Okapi index built from the FAISS docstore chunks."""
    global _bm25_cache
    if _bm25_cache is not None and vector_store is _vector_store_cache:
        return _bm25_cache

    all_docs = _get_all_docs(vector_store)
    if not all_docs:
        return None

    tokenized_corpus = [_tokenize(doc.page_content) for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    if vector_store is _vector_store_cache:
        _bm25_cache = (bm25, all_docs)
    return bm25, all_docs


def _doc_key(doc: Document) -> Tuple[str, int, str]:
    return (
        str(doc.metadata.get("source", "")),
        int(doc.metadata.get("page", 1)),
        doc.page_content.strip(),
    )


def hybrid_search(
    query: str,
    k: int = TOP_K,
    filename: Optional[str] = None,
    use_hybrid: Optional[bool] = None,
    vector_store: Optional[FAISS] = None,
) -> List[Tuple[Document, float]]:
    """
    Retrieves top-k relevant chunks using either:
    - Hybrid RAG (Dense FAISS + Sparse BM25 + Reciprocal Rank Fusion)
    - Dense-only FAISS (when use_hybrid=False or HYBRID_ENABLED=false)

    Supports optional filename filtering for scoped legal search & comparison.
    Returns list of (Document, score) tuples sorted highest-score first.
    """
    if not query or not query.strip() or k <= 0:
        return []

    store = vector_store if vector_store is not None else get_vector_store()
    if store is None:
        return []

    hybrid = HYBRID_ENABLED if use_hybrid is None else use_hybrid
    all_docs = _get_all_docs(store)
    if not all_docs:
        return []

    # Candidate pool larger than k when filtering or fusing ranked lists
    candidate_k = min(len(all_docs), max(k * 4, 20) if (filename or hybrid) else k)

    # 1. Dense retrieval (FAISS IndexFlatL2 -> smaller distance = better)
    dense_raw = store.similarity_search_with_score(query, k=candidate_k)
    dense_ranked: List[Tuple[Document, float]] = []
    seen_dense = set()
    for doc, l2_dist in dense_raw:
        if filename and doc.metadata.get("source") != filename:
            continue
        key = _doc_key(doc)
        if key in seen_dense:
            continue
        seen_dense.add(key)
        sim_score = 1.0 / (1.0 + max(float(l2_dist), 0.0))
        dense_ranked.append((doc, sim_score))

    if not hybrid:
        return dense_ranked[:k]

    # 2. Sparse retrieval (BM25 exact keyword / clause-number matching)
    bm25_data = _get_bm25_index(store)
    sparse_ranked: List[Document] = []
    if bm25_data is not None:
        bm25, corpus_docs = bm25_data
        query_tokens = _tokenize(query)
        if query_tokens:
            scores = bm25.get_scores(query_tokens)
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True,
            )
            seen_sparse = set()
            for idx in ranked_indices:
                if scores[idx] <= 0:
                    break
                doc = corpus_docs[idx]
                if filename and doc.metadata.get("source") != filename:
                    continue
                key = _doc_key(doc)
                if key in seen_sparse:
                    continue
                seen_sparse.add(key)
                sparse_ranked.append(doc)
                if len(sparse_ranked) >= candidate_k:
                    break

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores: Dict[Tuple[str, int, str], float] = {}
    doc_lookup: Dict[Tuple[str, int, str], Document] = {}

    for rank, (doc, _) in enumerate(dense_ranked, start=1):
        key = _doc_key(doc)
        doc_lookup[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)

    for rank, doc in enumerate(sparse_ranked, start=1):
        key = _doc_key(doc)
        doc_lookup[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)

    fused = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    return [(doc_lookup[key], round(score, 6)) for key, score in fused[:k]]


def get_page_text(filename: str, page_number: int, window: int = 0) -> Dict:
    """
    Reads full text of a 1-indexed PDF page (and optional neighboring pages via window)
    to recover complete context around chunk boundaries.
    """
    file_path = safe_upload_path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"Document '{Path(filename).name}' was not found in uploads.")

    doc = fitz.open(file_path)
    try:
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            raise ValueError(f"Page number must be between 1 and {total_pages}.")

        safe_window = max(0, min(window, 2))
        start_page = max(1, page_number - safe_window)
        end_page = min(total_pages, page_number + safe_window)

        pages = []
        for p in range(start_page, end_page + 1):
            text = doc[p - 1].get_text("text").strip()
            pages.append({"page": p, "text": text})

        return {
            "filename": Path(filename).name,
            "total_pages": total_pages,
            "requested_page": page_number,
            "pages": pages,
        }
    finally:
        doc.close()


def get_document_outline(filename: str) -> Dict:
    """Extracts page count and first non-empty line per page as a lightweight outline."""
    file_path = safe_upload_path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"Document '{Path(filename).name}' was not found in uploads.")

    doc = fitz.open(file_path)
    try:
        outline = []
        for idx in range(len(doc)):
            lines = [ln.strip() for ln in doc[idx].get_text("text").splitlines() if ln.strip()]
            heading = lines[0][:120] if lines else "(No text on page)"
            outline.append({"page": idx + 1, "heading_preview": heading})

        return {
            "filename": Path(filename).name,
            "total_pages": len(doc),
            "pages": outline,
        }
    finally:
        doc.close()


def add_documents_to_index(chunks: List[Document], filename: str) -> int:
    """
    Adds new document chunks to the FAISS index (creating or updating it),
    persists index to data/faiss_index/, invalidates caches, and updates manifest.json.
    """
    if not chunks:
        return 0

    embeddings = get_embeddings()
    vector_store = get_vector_store(force_reload=True)

    if vector_store is None:
        vector_store = FAISS.from_documents(chunks, embeddings)
    else:
        vector_store.add_documents(chunks)

    vector_store.save_local(folder_path=str(INDEX_DIR))
    _invalidate_caches()

    manifest = load_manifest()
    manifest["documents"][filename] = {
        "filename": filename,
        "chunks_indexed": len(chunks),
        "uploaded_at": datetime.now().isoformat(),
    }
    save_manifest(manifest)

    return len(chunks)


def delete_document_from_index(filename: str) -> Tuple[bool, str]:
    """
    Deletes a document:
    1. Removes PDF file from data/uploads/
    2. Removes entry from manifest.json
    3. Rebuilds FAISS index using remaining uploaded PDFs and invalidates caches.
    """
    manifest = load_manifest()
    if filename not in manifest["documents"]:
        return False, f"Document '{filename}' is not in the index manifest."

    upload_file = safe_upload_path(filename)
    if upload_file.exists():
        upload_file.unlink()

    del manifest["documents"][filename]
    save_manifest(manifest)

    remaining_docs = manifest.get("documents", {})

    faiss_file = INDEX_DIR / "index.faiss"
    pkl_file = INDEX_DIR / "index.pkl"
    if faiss_file.exists():
        faiss_file.unlink()
    if pkl_file.exists():
        pkl_file.unlink()

    _invalidate_caches()

    if not remaining_docs:
        return True, f"Document '{filename}' deleted. Index is now empty."

    all_chunks: List[Document] = []
    embeddings = get_embeddings()

    for remaining_file in list(remaining_docs.keys()):
        file_path = safe_upload_path(remaining_file)
        if file_path.exists():
            chunks = load_and_split_pdf(file_path, remaining_file)
            all_chunks.extend(chunks)
            manifest["documents"][remaining_file]["chunks_indexed"] = len(chunks)

    save_manifest(manifest)

    if all_chunks:
        new_vector_store = FAISS.from_documents(all_chunks, embeddings)
        new_vector_store.save_local(folder_path=str(INDEX_DIR))
        _invalidate_caches()

    return True, f"Document '{filename}' successfully deleted and index rebuilt."
