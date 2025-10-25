from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class DocumentUpload(BaseModel):
    """Schema for document upload response"""
    document_id: str
    filename: str
    file_size: int
    num_chunks: int
    uploaded_at: datetime


class DocumentChunk(BaseModel):
    """Schema for a text chunk"""
    chunk_id: str
    document_id: str
    content: str
    chunk_index: int
    metadata: dict


class DocumentInfo(BaseModel):
    """Schema for document information"""
    document_id: str
    filename: str
    file_size: int
    num_chunks: int
    uploaded_at: datetime
    file_type: str


class DocumentList(BaseModel):
    """Schema for list of documents"""
    documents: List[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    """Schema for deletion response"""
    success: bool
    message: str
    document_id: Optional[str] = None