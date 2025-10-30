from pydantic import BaseModel, Field
from typing import List, Optional,Dict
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


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="The question to ask")
    include_diagram: bool = Field(default=True, description="Whether to generate a diagram")
    top_k: int = Field(default=5, ge=1, le=10, description="Number of context chunks to retrieve")


class ContextChunk(BaseModel):
    text: str
    source: str
    score: float
    metadata: Dict = {}


class QueryResponse(BaseModel):
    query: str
    answer: str
    diagram: Optional[str] = None
    diagram_status: str = Field(
        default="not_requested",
        description="Status: generated, not_requested, not_applicable, or failed"
    )
    context_chunks: List[ContextChunk]
    processing_time: float
    timestamp: datetime = Field(default_factory=datetime.now)


class DiagramValidationRequest(BaseModel):
    diagram: str = Field(..., description="Mermaid diagram syntax to validate")


class DiagramValidationResponse(BaseModel):
    is_valid: bool
    error_message: Optional[str] = None
    sanitized_diagram: Optional[str] = None
    metadata: Dict[str, str] = {}