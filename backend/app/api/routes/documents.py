from fastapi import APIRouter, UploadFile, File, HTTPException
from app.models.schemas import DocumentUpload, DocumentList, DeleteResponse
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import get_vector_store
from app.utils.helpers import save_upload_file, validate_file_size, validate_file_type
from app.config import get_settings
import os
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

processor = DocumentProcessor()
vector_store = get_vector_store()
settings = get_settings()


@router.post("/upload", response_model=DocumentUpload)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document."""
    try:
        # Validate file type
        if not validate_file_type(file.filename):
            raise HTTPException(status_code=400, detail="Invalid file type. Supported: PDF, DOCX, TXT")
        
        # Save file
        file_path = await save_upload_file(file, settings.upload_dir)
        
        # Process document
        document_id, chunks = processor.process_document(file_path, file.filename)
        
        # Add to vector store
        vector_store.add_documents(chunks)
        
        # Clean up uploaded file
        os.remove(file_path)
        
        return DocumentUpload(
            document_id=document_id,
            filename=file.filename,
            file_size=os.path.getsize(file_path) if os.path.exists(file_path) else 0,
            num_chunks=len(chunks),
            uploaded_at=chunks[0]['metadata']['uploaded_at']
        )
        
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/", response_model=DocumentList)
async def list_documents():
    """List all documents."""
    try:
        documents = vector_store.list_documents()
        return DocumentList(documents=documents, total=len(documents))
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str):
    """Delete a document."""
    try:
        success = vector_store.delete_document(document_id)
        return DeleteResponse(
            success=success,
            message="Document deleted successfully" if success else "Document not found",
            document_id=document_id
        )
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))