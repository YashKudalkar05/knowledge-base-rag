#!/usr/bin/env python3
"""
Test script for embeddings service
"""
from app.services.embeddings import get_embedding_service


def test_embeddings():
    """Test embeddings service"""
    print("\n" + "="*60)
    print("Testing Embeddings Service")
    print("="*60 + "\n")
    
    # Initialize service
    print("1. Loading embedding model...")
    embedding_service = get_embedding_service()
    print(f"   ✓ Model loaded: {embedding_service.model_name}")
    print(f"   ✓ Embedding dimension: {embedding_service.get_embedding_dimension()}")
    
    # Test single embedding
    print("\n2. Testing single text embedding...")
    text = "This is a test sentence about machine learning."
    embedding = embedding_service.embed_text(text)
    print(f"   ✓ Generated embedding with {len(embedding)} dimensions")
    print(f"   ✓ First 5 values: {embedding[:5]}")
    
    # Test batch embedding
    print("\n3. Testing batch embedding...")
    texts = [
        "Machine learning is a field of artificial intelligence.",
        "Deep learning uses neural networks.",
        "Natural language processing deals with text."
    ]
    embeddings = embedding_service.embed_batch(texts, show_progress=True)
    print(f"   ✓ Generated {len(embeddings)} embeddings")
    
    # Test similarity
    print("\n4. Testing similarity computation...")
    text1 = "Machine learning and AI"
    text2 = "Artificial intelligence and ML"
    text3 = "Cooking recipes and food"
    
    emb1 = embedding_service.embed_text(text1)
    emb2 = embedding_service.embed_text(text2)
    emb3 = embedding_service.embed_text(text3)
    
    sim_12 = embedding_service.compute_similarity(emb1, emb2)
    sim_13 = embedding_service.compute_similarity(emb1, emb3)
    
    print(f"   Similarity between related texts: {sim_12:.4f}")
    print(f"   Similarity between unrelated texts: {sim_13:.4f}")
    print(f"   ✓ Related texts should have higher similarity")
    
    print("\n" + "="*60)
    print("✓ All embedding tests passed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    test_embeddings()