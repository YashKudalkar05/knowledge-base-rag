from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # LLM Configuration
    llm_provider: str = "ollama" 
    
    # Ollama Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "phi3:mini"
    
    
    # Application Settings
    app_name: str = "Knowledge Base RAG"
    app_version: str = "1.0.0"
    debug: bool = True
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    
    # ChromaDB Configuration
    chroma_db_path: str = "./data/chroma_db"
    collection_name: str = "knowledge_base"
    
    # Embedding Model
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # Upload Configuration
    upload_dir: str = "./data/uploads"
    max_upload_size: int = 10485760
    
    # RAG Configuration
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_results: int = 5
    
    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "allow"


@lru_cache()
def get_settings() -> Settings:
    return Settings()