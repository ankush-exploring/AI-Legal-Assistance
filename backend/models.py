from typing import List, Optional
from pydantic import BaseModel, Field

class ChatMessage(BaseModel):
    role: str = Field(..., description="Role of the sender: 'user' or 'assistant'")
    content: str = Field(..., description="Message text content")

class ChatRequest(BaseModel):
    question: str = Field(..., description="User query about legal documents")
    history: Optional[List[ChatMessage]] = Field(default=[], description="Prior chat history")

class SourceItem(BaseModel):
    filename: str = Field(..., description="Source document filename")
    page: int = Field(..., description="1-indexed page number in the document")
    snippet: str = Field(..., description="Excerpt of the source context")

class ChatResponse(BaseModel):
    answer: str = Field(..., description="Generated answer from RAG chain")
    sources: List[SourceItem] = Field(default=[], description="Cited source clauses and pages")

class DocumentItem(BaseModel):
    filename: str = Field(..., description="Indexed filename")
    chunks_indexed: int = Field(..., description="Number of text chunks indexed for this file")
    uploaded_at: str = Field(..., description="Timestamp of document processing")

class DocumentListResponse(BaseModel):
    documents: List[DocumentItem]
    total_documents: int
    total_chunks: int

class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks_indexed: int
