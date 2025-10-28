from fastapi import APIRouter, HTTPException, Depends
from app.models.schemas import (
    QueryRequest, QueryResponse, ContextChunk,
    DiagramValidationRequest, DiagramValidationResponse
)
from app.services.llm_service import LLMService
from app.services.vector_store import VectorStore
from app.services.diagram_generator import diagram_generator
from app.config import get_settings
import time
import logging
import os
print("OPENAI KEY: ",os.getenv("OPENAI_API_KEY"))

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/queries", tags=["queries"])

# Initialize services
llm_service = LLMService()
vector_store = VectorStore()
settings = get_settings()


@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Ask a question and get an answer with optional diagram generation.
    """
    start_time = time.time()
    
    try:
        # Retrieve relevant context from vector store
        search_results = vector_store.search(
            query=request.query,
            top_k=request.top_k
        )
        
        if not search_results:
            raise HTTPException(
                status_code=404,
                detail="No documents found in the knowledge base. Please upload documents first."
            )
        
        # Format context chunks
        context_chunks = []
        for result in search_results:
            # Ensure chunk_index and total_chunks are strings
            metadata = result['metadata'].copy()  # avoid modifying original
            if 'chunk_index' in metadata:
                metadata['chunk_index'] = str(metadata['chunk_index'])
            if 'total_chunks' in metadata:
                metadata['total_chunks'] = str(metadata['total_chunks'])

            chunk = ContextChunk(
                text=result['content'],
                source=result['metadata'].get('source', 'Unknown'),
                score=result['similarity'],
                metadata=metadata
            )
            context_chunks.append(chunk)
        
        # Generate response with LLM
        llm_response = llm_service.generate_response(
            query=request.query,
            context_chunks=[chunk.dict() for chunk in context_chunks],
            include_diagram=request.include_diagram
        )
        
        processing_time = time.time() - start_time
        
        return QueryResponse(
            query=request.query,
            answer=llm_response['answer'],
            diagram=llm_response.get('diagram'),
            context_chunks=context_chunks,
            processing_time=round(processing_time, 2)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@router.post("/validate-diagram", response_model=DiagramValidationResponse)
async def validate_diagram(request: DiagramValidationRequest):
    """
    Validate Mermaid diagram syntax.
    """
    try:
        is_valid, error_message = diagram_generator.validate_mermaid_syntax(
            request.diagram
        )
        
        metadata = {}
        if is_valid:
            metadata = diagram_generator.get_diagram_metadata(request.diagram)
        
        return DiagramValidationResponse(
            is_valid=is_valid,
            error_message=error_message,
            metadata=metadata
        )
        
    except Exception as e:
        logger.error(f"Error validating diagram: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sample-diagram/{diagram_type}")
async def get_sample_diagram(diagram_type: str):
    """
    Get a sample Mermaid diagram for testing.
    """
    try:
        diagram = diagram_generator.create_sample_diagram(diagram_type)
        metadata = diagram_generator.get_diagram_metadata(diagram)
        
        return {
            "diagram": diagram,
            "metadata": metadata
        }
        
    except Exception as e:
        logger.error(f"Error creating sample diagram: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))