from fastapi import FastAPI

app = FastAPI(title="Knowledge Base RAG")

@app.get("/")
async def root():
    return {"message": "Knowledge Base RAG API is running!"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
    