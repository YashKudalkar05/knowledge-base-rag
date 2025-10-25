from pydantic_settings import BaseSettings
from functools import lru_cache
from pydantic import ConfigDict

class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # OpenAI
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    
    # Application
    app_name: str = "Knowledge Base RAG"
    upload_dir: str = "data/uploads"
    chroma_db_dir: str = "data/chroma_db"
    max_upload_size_mb: int = 10
    
    # Embedding
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # RAG
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_results: int = 5
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    
    model_config = ConfigDict(env_file=".env", case_sensitive=False)

@lru_cache()
def get_settings() -> Settings:
    """Cache settings to avoid reading .env multiple times"""
    return Settings()