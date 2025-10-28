import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Tuple
import os
from datetime import datetime

from app.config import get_settings
from app.services.embeddings import get_embedding_service


class VectorStore:
    """ChromaDB vector store for document chunks"""
    
    def __init__(self):
        self.settings = get_settings()
        self.embedding_service = get_embedding_service()
        self.client = None
        self.collection = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client and collection"""
        # Create data directory if it doesn't exist
        os.makedirs(self.settings.chroma_db_dir, exist_ok=True)
        
        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.PersistentClient(
            path=self.settings.chroma_db_dir,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_or_create_collection(
                name="knowledge_base",
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
            print(f"ChromaDB collection initialized: {self.collection.count()} documents")
        except Exception as e:
            print(f"Error initializing collection: {e}")
            raise
    
    def add_documents(self, chunks: List[Dict]) -> bool:
        """
        Add document chunks to the vector store
        
        Args:
            chunks: List of chunk dictionaries with 'chunk_id', 'content', 'metadata'
            
        Returns:
            True if successful
        """
        try:
            # Extract data from chunks
            ids = [chunk['chunk_id'] for chunk in chunks]
            documents = [chunk['content'] for chunk in chunks]
            metadatas = [chunk['metadata'] for chunk in chunks]
            
            # Generate embeddings in batch
            print(f"Generating embeddings for {len(documents)} chunks...")
            embeddings = self.embedding_service.embed_batch(
                documents, 
                batch_size=32, 
                show_progress=True
            )
            
            # Add to ChromaDB
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            print(f"Added {len(chunks)} chunks to vector store")
            return True
            
        except Exception as e:
            print(f"Error adding documents: {e}")
            raise
    
    def search(self, query: str, top_k: int = None, filter_dict: Optional[Dict] = None) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query: Search query text
            top_k: Number of results to return (default from settings)
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results with content, metadata, and similarity scores
        """
        if top_k is None:
            top_k = self.settings.top_k_results
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.embed_text(query)
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_dict,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    formatted_results.append({
                        'chunk_id': results['ids'][0][i],
                        'content': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i],
                        'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                    })
            
            return formatted_results
            
        except Exception as e:
            print(f"Error searching documents: {e}")
            raise
    
    # def delete_document(self, document_id: str) -> bool:
    #     """
    #     Delete all chunks belonging to a document
        
    #     Args:
    #         document_id: Document ID to delete
            
    #     Returns:
    #         True if successful
    #     """
    #     try:
    #         # Get all chunks for this document
    #         results = self.collection.get(
    #             where={"document_id": document_id},
    #             include=[]
    #         )
            
    #         if results['ids']:
    #             # Delete the chunks
    #             self.collection.delete(ids=results['ids'])
    #             print(f"Deleted {len(results['ids'])} chunks for document {document_id}")
    #             print(self.collection.peek())

    #             return True
    #         else:
    #             print(f"No chunks found for document {document_id}")
    #             return False
                

    #     except Exception as e:
    #         print(f"Error deleting document: {e}")
    #         raise
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete all chunks belonging to a document.
        """
        try:
            results = self.collection.get(where={"document_id": document_id}, include=[])
            chunk_ids = results.get('ids', [])

            if not chunk_ids:
                print(f"[Delete] No chunks found for document {document_id}")
                return False

            # Delete chunks
            self.collection.delete(ids=chunk_ids)

            print(f"[Delete] Deleted {len(chunk_ids)} chunks for document {document_id}")
            return True

        except Exception as e:
            print(f"Error deleting document {document_id}: {e}")
            raise

    def get_document_info(self, document_id: str) -> Optional[Dict]:
        """
        Get information about a specific document
        
        Args:
            document_id: Document ID
            
        Returns:
            Document information or None if not found
        """
        try:
            results = self.collection.get(
                where={"document_id": document_id},
                include=["metadatas"]
            )
            
            if results['ids']:
                # Get metadata from first chunk
                metadata = results['metadatas'][0]
                return {
                    'document_id': document_id,
                    'filename': metadata.get('filename'),
                    'file_type': metadata.get('file_type'),
                    'num_chunks': len(results['ids']),
                    'uploaded_at': metadata.get('uploaded_at')
                }
            
            return None
            
        except Exception as e:
            print(f"Error getting document info: {e}")
            return None
    
    def list_documents(self) -> List[Dict]:
        """List all documents in the vector store"""
        try:
            # Get all chunks
            results = self.collection.get(include=["metadatas"])
            
            if not results['ids']:
                return []
            
            # Group by document_id
            documents = {}
            for i, chunk_id in enumerate(results['ids']):
                metadata = results['metadatas'][i]
                doc_id = metadata.get('document_id')
                
                if doc_id and doc_id not in documents:
                    documents[doc_id] = {
                        'document_id': doc_id,
                        'filename': metadata.get('filename', 'Unknown'),
                        'file_type': metadata.get('file_type', 'Unknown'),
                        'file_size': int(metadata.get('file_size', 0)),  # Added
                        'uploaded_at': metadata.get('uploaded_at', ''),
                        'num_chunks': 0
                    }
                
                if doc_id:
                    documents[doc_id]['num_chunks'] += 1
            
            return list(documents.values())
        
        except Exception as e:
            print(f"Error listing documents: {e}")
            return []
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            documents = self.list_documents()
            
            return {
                'total_chunks': count,
                'total_documents': len(documents),
                'embedding_dimension': self.embedding_service.get_embedding_dimension()
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {}
    
    def reset_collection(self) -> bool:
        """
        Delete all data from the collection (use with caution!)
        
        Returns:
            True if successful
        """
        try:
            # Delete the collection
            self.client.delete_collection(name="knowledge_base")
            
            # Recreate it
            self.collection = self.client.create_collection(
                name="knowledge_base",
                metadata={"hnsw:space": "cosine"}
            )
            
            print("Collection reset successfully")
            return True
            
        except Exception as e:
            print(f"Error resetting collection: {e}")
            return False


def get_vector_store() -> VectorStore:
    """Get vector store instance (will be cached at app level)"""
    return VectorStore()

