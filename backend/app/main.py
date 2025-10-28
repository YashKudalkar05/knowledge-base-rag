from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import get_settings
import logging
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="Personal Knowledge Base with Auto-Generated Diagrams"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes when they exist
try:
    from app.api.routes import queries
    app.include_router(queries.router)
except ImportError:
    pass

try:
    from app.api.routes import documents
    app.include_router(documents.router)
except ImportError:
    pass


@app.get("/")
async def root():
    return {
        "message": "Personal Knowledge Base API",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}