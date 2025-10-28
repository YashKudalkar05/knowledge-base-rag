from app.services.vector_store import get_vector_store

vs = get_vector_store()
print("Total chunks:", vs.collection.count())

# List all documents
docs = vs.list_documents()
for doc in docs:
    print(doc)