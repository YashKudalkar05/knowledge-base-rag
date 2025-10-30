from fastapi import APIRouter, HTTPException
from app.models.schemas import QueryRequest, QueryResponse, ContextChunk
from app.services.llm_service import LLMService
from app.services.vector_store import VectorStore
from app.config import get_settings
import time
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/queries", tags=["queries"])

print("=" * 50)
print("QUERIES ROUTER LOADED")
print("=" * 50)

# Initialize services
llm_service = LLMService()
vector_store = VectorStore()
settings = get_settings()


@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """Ask a question and get an answer."""
    logger.info(f"Received query: {request.query}")
    start_time = time.time()
    
    try:
        # Retrieve relevant context from vector store
        search_results = vector_store.search(
            query=  request.query,
            top_k = request.top_k
        )
        
        logger.info(f"Found {len(search_results)} search results")
        
        if not search_results:
            raise HTTPException(
                status_code=404,
                detail="No documents found in the knowledge base. Please upload documents first."
            )
        
        # Format context chunks
        context_chunks = []
        for result in search_results:
            metadata = result['metadata'].copy()
            if 'chunk_index' in metadata:
                metadata['chunk_index'] = str(metadata['chunk_index'])
            if 'total_chunks' in metadata:
                metadata['total_chunks'] = str(metadata['total_chunks'])

            chunk = ContextChunk(
                text=result['content'],
                source=result['metadata'].get('filename', 'Unknown'),
                score=result['similarity'],
                metadata=metadata
            )
            context_chunks.append(chunk)
        
        logger.info(f"Formatted {len(context_chunks)} context chunks")
        
        # Generate response with LLM
        logger.info("Calling LLM service...")
        llm_response = llm_service.generate_response(
            query=request.query,
            context_chunks=[chunk.dict() for chunk in context_chunks]
        )
        
        processing_time = time.time() - start_time
        logger.info(f"Query processed in {processing_time:.2f}s")

        return QueryResponse(
            query=request.query,
            answer=llm_response['answer'],
            context_chunks=context_chunks,
            processing_time=round(processing_time, 2)
        )
        
    except HTTPException:
 
        raise
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")