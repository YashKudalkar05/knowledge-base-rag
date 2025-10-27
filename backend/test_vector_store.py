#!/usr/bin/env python3
"""
Test script for vector store functionality
"""
from app.services.vector_store import VectorStore
from app.services.document_processor import DocumentProcessor
import sys
from pathlib import Path


def test_vector_store_basic():
    """Test basic vector store operations"""
    print("\n" + "="*60)
    print("Testing Vector Store - Basic Operations")
    print("="*60 + "\n")
    
    # Initialize vector store
    print("1. Initializing vector store...")
    vector_store = VectorStore()
    
    # Get stats
    stats = vector_store.get_collection_stats()
    print(f"   ✓ Collection stats: {stats}")
    
    # Test data
    print("\n2. Adding test documents...")
    test_chunks = [
        {
            'chunk_id': 'test_doc1_chunk_0',
            'document_id': 'test_doc1',
            'content': 'Machine learning is a subset of artificial intelligence that focuses on algorithms.',
            'metadata': {
                'filename': 'test.txt',
                'file_type': '.txt',
                'chunk_index': 0,
                'document_id': 'test_doc1',
                'uploaded_at': '2024-01-01T00:00:00'
            }
        },
        {
            'chunk_id': 'test_doc1_chunk_1',
            'document_id': 'test_doc1',
            'content': 'Deep learning is a type of machine learning that uses neural networks with multiple layers.',
            'metadata': {
                'filename': 'test.txt',
                'file_type': '.txt',
                'chunk_index': 1,
                'document_id': 'test_doc1',
                'uploaded_at': '2024-01-01T00:00:00'
            }
        }
    ]
    
    vector_store.add_documents(test_chunks)
    print(f"   ✓ Added {len(test_chunks)} test chunks")
    
    # Test search
    print("\n3. Testing search...")
    query = "What is machine learning?"
    results = vector_store.search(query, top_k=2)
    
    print(f"   Query: '{query}'")
    print(f"   Found {len(results)} results:")
    for i, result in enumerate(results, 1):
        print(f"\n   Result {i}:")
        print(f"   - Similarity: {result['similarity']:.4f}")
        print(f"   - Content: {result['content'][:100]}...")
    
    # Test document listing
    print("\n4. Listing all documents...")
    documents = vector_store.list_documents()
    print(f"   ✓ Found {len(documents)} documents")
    for doc in documents:
        print(f"   - {doc['filename']}: {doc['num_chunks']} chunks")
    
    # Test document info
    print("\n5. Getting document info...")
    doc_info = vector_store.get_document_info('test_doc1')
    if doc_info:
        print(f"   ✓ Document info: {doc_info}")
    
    print("\n" + "="*60)
    print("✓ All basic tests passed!")
    print("="*60 + "\n")


def test_with_real_document(file_path: str):
    """Test with a real document"""
    print("\n" + "="*60)
    print("Testing Vector Store - Real Document")
    print("="*60 + "\n")
    
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return
    
    # Process document
    print("1. Processing document...")
    processor = DocumentProcessor()
    filename = Path(file_path).name
    document_id, chunks = processor.process_document(file_path, filename)
    print(f"   ✓ Document ID: {document_id}")
    print(f"   ✓ Generated {len(chunks)} chunks")
    
    # Add to vector store
    print("\n2. Adding to vector store...")
    vector_store = VectorStore()
    vector_store.add_documents(chunks)
    print(f"   ✓ Added to vector store")
    
    # Test search
    print("\n3. Testing search...")
    query = input("   Enter search query: ")
    results = vector_store.search(query, top_k=3)
    
    print(f"\n   Found {len(results)} results:")
    for i, result in enumerate(results, 1):
        print(f"\n   Result {i} (similarity: {result['similarity']:.4f}):")
        print(f"   {'-'*50}")
        print(f"   {result['content'][:200]}...")
        print(f"   {'-'*50}")
    
    # Get stats
    print("\n4. Collection statistics...")
    stats = vector_store.get_collection_stats()
    print(f"   {stats}")
    
    print("\n" + "="*60)
    print("✓ Real document test completed!")
    print("="*60 + "\n")


def reset_store():
    """Reset the vector store"""
    print("\n⚠️  WARNING: This will delete all data!")
    confirm = input("Type 'yes' to confirm: ")
    
    if confirm.lower() == 'yes':
        vector_store = VectorStore()
        vector_store.reset_collection()
        print("✓ Vector store reset successfully")
    else:
        print("Reset cancelled")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python test_vector_store.py basic              # Run basic tests")
        print("  python test_vector_store.py doc <file_path>    # Test with document")
        print("  python test_vector_store.py reset              # Reset vector store")
        sys.exit(1)
    
    command = sys.argv[1]
    print("running")
    if command == "basic":
        test_vector_store_basic()
    elif command == "doc" and len(sys.argv) > 2:
        test_with_real_document(sys.argv[2])
    elif command == "reset":
        reset_store()
    else:
        print("Invalid command. Use 'basic', 'doc <file>', or 'reset'")