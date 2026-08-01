from pathlib import Path
from typing import List
import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.config import CHUNK_SIZE, CHUNK_OVERLAP

def load_and_split_pdf(file_path: Path, filename: str) -> List[Document]:
    """
    Extracts text per page from a PDF file using PyMuPDF (fitz),
    preserves metadata (source filename and 1-indexed page number),
    and splits into text chunks using RecursiveCharacterTextSplitter.
    """
    doc = fitz.open(file_path)
    page_documents: List[Document] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        if text:
            # 1-indexed page number
            metadata = {
                "source": filename,
                "page": page_num + 1
            }
            page_documents.append(Document(page_content=text, metadata=metadata))

    doc.close()

    if not page_documents:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(page_documents)
    return chunks
