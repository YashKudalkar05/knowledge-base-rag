#!/usr/bin/env python3
"""
Quick test script for document processor
"""
import sys
from pathlib import Path
from app.services.document_processor import DocumentProcessor


def test_processor(file_path: str):
    """Test document processor with a file"""
    processor = DocumentProcessor()
    
    print(f"\n{'='*60}")
    print(f"Testing Document Processor")
    print(f"{'='*60}\n")
    
    print(f"File: {file_path}")
    
    # Check if file exists
    if not Path(file_path).exists():
        print(f" File not found: {file_path}")
        return
    
    try:
        # Process document
        filename = Path(file_path).name
        document_id, chunks = processor.process_document(file_path, filename)
        
        print(f"✓ Document ID: {document_id}")
        print(f"✓ Number of chunks: {len(chunks)}")
        print(f"\nFirst chunk preview:")
        print(f"{'-'*60}")
        print(chunks[0]['content'][:300] + "...")
        print(f"{'-'*60}")
        
        print(f"\nChunk metadata:")
        print(chunks[0]['metadata'])
        
    except Exception as e:
        print(f" Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_processor.py <path_to_document>")
        print("\nExample:")
        print("  python test_processor.py sample.pdf")
        sys.exit(1)
    print("running")
    test_processor(sys.argv[1])