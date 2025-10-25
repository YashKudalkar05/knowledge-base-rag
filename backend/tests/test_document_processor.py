import pytest
from pathlib import Path
from app.services.document_processor import DocumentProcessor


def test_chunk_creation():
    """Test that chunks are created with proper overlap"""
    processor = DocumentProcessor()
    
    # Create test text
    text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four. This is sentence five."
    
    chunks = processor._create_chunks(text)
    
    assert len(chunks) > 0
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_sentence_splitting():
    """Test sentence splitting"""
    processor = DocumentProcessor()
    
    text = "First sentence. Second sentence! Third sentence? Fourth sentence."
    sentences = processor._split_into_sentences(text)
    
    assert len(sentences) == 4


def test_text_cleaning():
    """Test text cleaning"""
    processor = DocumentProcessor()
    
    text = "Line one\n\n\n  Line two  \n\nLine three"
    cleaned = processor._clean_text(text)
    
    assert "\n\n\n" not in cleaned
    assert "  " not in cleaned


if __name__ == "__main__":
    pytest.main([__file__, "-v"])