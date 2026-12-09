import chromadb
from rag_app.config import (
    CHROMA_PATH,
    COLLECTION_NAME
)


def get_chroma_client():
    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )
    return client


def get_collection():
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )
    return collection
