#!/usr/bin/env python3
"""
Integration test: Document upload to search
"""
import sys
from pathlib import Path
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStore


def full_pipeline_test(file_path: str):
    """Test the full pipeline from document to search"""
    print("\n" + "="*60)
    print("Full Pipeline Integration Test")
    print("="*60 + "\n")
    
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return
    
    # Step 1: Process document
    print("Step 1: Processing document...")
    processor = DocumentProcessor()
    filename = Path(file_path).name
    document_id, chunks = processor.process_document(file_path, filename)
    
    print(f"   ✓ Document ID: {document_id}")
    print(f"   ✓ Filename: {filename}")
    print(f"   ✓ Chunks created: {len(chunks)}")
    print(f"   ✓ First chunk preview: {chunks[0]['content'][:100]}...")
    
    # Step 2: Store in vector database
    print("\nStep 2: Storing in vector database...")
    vector_store = VectorStore()
    vector_store.add_documents(chunks)
    print(f"   ✓ Stored {len(chunks)} chunks")
    
    # Step 3: Verify storage
    print("\nStep 3: Verifying storage...")
    doc_info = vector_store.get_document_info(document_id)
    print(f"   ✓ Document info: {doc_info}")
    
    # Step 4: Test search
    print("\nStep 4: Testing semantic search...")
    test_queries = [
        "What is the main topic?",
        "Can you summarize the key points?",
    ]
    
    for query in test_queries:
        print(f"\n   Query: '{query}'")
        results = vector_store.search(query, top_k=2)
        
        for i, result in enumerate(results, 1):
            print(f"   Result {i} (similarity: {result['similarity']:.4f}):")
            print(f"      {result['content'][:150]}...")
    
    # Step 5: Collection stats
    print("\nStep 5: Collection statistics...")
    stats = vector_store.get_collection_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print("\n" + "="*60)
    print("✓ Full pipeline test completed successfully!")
    print("="*60 + "\n")
    
    return document_id


if __name__ == "__main__":
    print("running")
    if len(sys.argv) < 2:
        print("Usage: python test_integration.py <path_to_document>")
        print("\nExample:")
        print("  python test_integration.py sample.pdf")
        sys.exit(1)
    
    full_pipeline_test(sys.argv[1])